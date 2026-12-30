"""Reproduce the two-way transfer experiment entirely from versioned files."""

import json
from math import isfinite
from statistics import mean, median
from typing import Any

import numpy as np

from eval.audit.data import save
from eval.feed.calibration import fit
from eval.feed.collect import ROOT as OLD
from eval.feed.collect import profiles
from eval.feed.compare import metrics
from eval.feed.pair_report import interval
from eval.fusion.sample import PROFILES
from eval.fusion.sample import ROOT as NEW
from eval.length.run import REVISION, ROOT, digest

Row = dict[str, Any]
OTHER = {"older": "newer", "newer": "older"}


def ordered(
    ids: list[int], scores: list[float], minimum: float | None = None, *, inclusive: bool = False
) -> list[int]:
    if len(set(ids)) != len(ids) or not all(map(isfinite, scores)):
        raise ValueError("Invalid candidates")
    pairs = sorted(zip(ids, scores, strict=True), key=lambda p: -p[1])
    return [i for i, s in pairs if minimum is None or s > minimum or (inclusive and s == minimum)][
        :5
    ]


def boundary(logits: list[list[float]], targets: list[list[int]]) -> float:
    pairs = [
        (s, g) for row, y in zip(logits, targets, strict=True) for s, g in zip(row, y, strict=True)
    ]
    x = np.array([[s] for s, _ in pairs], dtype=float)
    y = np.array([g >= 2 for _, g in pairs], dtype=float)
    center, scale, beta = fit(x, y)
    if beta[1] <= 0:
        raise ValueError("Calibration is not increasing")
    # sigmoid(z) >= .5 iff z >= 0
    return float(center[0] - scale[0] * beta[0] / beta[1])


def select(
    pool: list[list[int]], scores: list[list[float]], cutoff: float
) -> dict[str, list[list[int]]]:
    options: dict[str, list[list[int]]] = {"order": [], "H6": [], "H7": []}
    for ids, row in zip(pool, scores, strict=True):
        options["order"].append(ordered(ids, row))
        options["H6"].append(ordered(ids, row, 0.0))
        options["H7"].append(ordered(ids, row, cutoff, inclusive=True))
    return options


def summarize(
    tops: dict[str, list[list[int]]], grades: list[list[int]], pool: list[list[int]]
) -> Row:
    n = [sum(g >= 2 for g in row) for row in grades]
    full = [i for i, v in enumerate(n) if v >= 5]
    few = [i for i, v in enumerate(n) if 0 < v < 5]
    empty = [i for i, v in enumerate(n) if not v]
    slots = [sum(grades[j][i] >= 2 for i in ids) for j, ids in enumerate(pool)]
    result: Row = {"full": full, "few": few, "empty": empty, "available": slots, "arms": {}}
    for arm, rankings in tops.items():
        rows = [metrics(ids, y) for ids, y in zip(rankings, grades, strict=True)]
        hits = [sum(g >= 2 for g in x["grades"]) for x in rows]
        found = sum(hits[j] for j in few)

        def ratio(total: int, hits_found: int = found) -> float | None:
            return hits_found / total if total else None

        stats = {k: mean(rows[j][k] for j in full) for k in ("precision", "recall", "ndcg")}
        stats["first"] = mean(
            int(bool(rows[j]["grades"]) and rows[j]["grades"][0] >= 2) for j in full
        )
        stats["hits"] = sum(hits[j] for j in full)
        result["arms"][arm] = {
            "full": stats,
            "few": {
                "hits": found,
                "extra": sum(len(rankings[j]) - hits[j] for j in few),
                "recall": ratio(sum(n[j] for j in few)),
                "pool_recall": None if arm == "current" else ratio(sum(slots[j] for j in few)),
            },
            "false_feeds": sum(bool(rankings[j]) for j in empty),
            "false_items": sum(len(rankings[j]) for j in empty),
            "profiles": rows,
        }
    arms = result["arms"]
    ordered_hits = arms["order"]["full"]["hits"]
    possible = sum(min(slots[j], 5) for j in full)
    for arm in ("order", "H6", "H7"):
        entry = arms[arm]
        entry["losses"] = {
            "retrieval": 5 * len(full) - possible,
            "sort": possible - ordered_hits,
            "cut": ordered_hits - entry["full"]["hits"],
        }
        entry["precision_delta_95"] = interval(
            [
                entry["profiles"][j]["precision"] - arms["current"]["profiles"][j]["precision"]
                for j in full
            ]
        )
    return result


def report() -> Row:
    lock = json.loads((ROOT / "lock.json").read_text())
    scores = json.loads((ROOT / "scores.json").read_text())
    assert scores["revision"] == REVISION
    controls = {
        "older": json.loads((NEW / "older.json").read_text())["rankings"],
        "newer": json.loads((NEW / "rankings.json").read_text()),
    }
    pools = {}
    logits = {}
    refs = {}
    output: Row = {"inference": {}}
    for name in OTHER:
        refs[name] = json.loads(((OLD if name == "older" else NEW) / "machine.json").read_text())
        assert [x["hash"] for x in refs[name]] == scores[name]["hashes"]
        tasks = profiles if name == "older" else PROFILES
        assert [x["goal_hash"] for x in lock[name]] == [digest(t) for t, _ in tasks]
        pools[name] = [x["ids"] for x in lock[name]]
        assert pools[name] == [r["retrieval"]["20"]["merged"] for r in controls[name]]
        rows = scores[name]["rows"]
        for j, (ids, values) in enumerate(zip(pools[name], rows, strict=True)):
            assert len(ids) == len(set(ids)) == 20 and all(0 <= i < len(refs[name]) for i in ids)
            assert [v["key"] for v in values] == [f"{name}/{j}/{i}" for i in ids]
        logits[name] = [[v["logit"] for v in row] for row in rows]
        output["inference"][name] = {
            "median_ms": median(sum(v["ms"] for v in row) for row in rows),
            "cut": sum(v["cut"] for row in rows for v in row),
        }
    for ref, offset in [("median", None), ("first", 0), ("second", 1)]:
        grades = {
            name: [
                [x["labels"][j] if offset is None else x["votes"][j][offset] for x in refs[name]]
                for j in range(len(pools[name]))
            ]
            for name in OTHER
        }
        output[ref] = {}
        for name, train in OTHER.items():
            targets = [[grades[train][j][i] for i in ids] for j, ids in enumerate(pools[train])]
            cutoff = boundary(logits[train], targets)
            tops = {arm: [x["results"][arm] for x in controls[name]] for arm in ("current", "H5")}
            tops.update(select(pools[name], logits[name], cutoff))
            output[ref][name] = {
                "trained_on": train,
                "cutoff": cutoff,
                **summarize(tops, grades[name], pools[name]),
            }
    return output


if __name__ == "__main__":
    data = report()
    save(ROOT / "report.json", data)
    for name, group in data["median"].items():
        print(name, group["cutoff"])
        for arm, item in group["arms"].items():
            print(arm, item["full"], item["few"], item["false_feeds"])
