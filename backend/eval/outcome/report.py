"""Measure selection on fixed H5 orders. New tasks are never calibration examples."""

import json
from math import isfinite
from statistics import mean, median
from typing import Any

from eval.audit.data import digest, save
from eval.feed.collect import ROOT as OLD
from eval.feed.compare import metrics
from eval.feed.pair_report import interval
from eval.fusion.sample import ROOT as NEW
from eval.length.report import OTHER, boundary
from eval.outcome.collect import ROOT, TASKS
from eval.outcome.pools import tasks

Row = dict[str, Any]
METHODS = ("subjects", "H9")


def read(key: str) -> Any:
    return json.loads((ROOT / f"{key}.json").read_text())


def accepted(ids: list[int], scores: list[float | None], cutoff: float) -> list[int]:
    if len(set(ids)) != len(ids) or not isfinite(cutoff):
        raise ValueError("Invalid input")
    selected = []
    for i, x in zip(ids, scores, strict=True):
        if x is None:
            continue
        if not isfinite(x):
            raise ValueError("Invalid similarity")
        if x >= cutoff:
            selected.append(i)
    return selected


def fit_cutoffs(pools: list[Row], scores: list[Row], historic: list[list[int]]) -> Row:
    result = {}
    for mode in METHODS:
        x = []
        y = []
        for j, labels in enumerate(historic):
            for i, s in zip(pools[j]["ids"], scores[j][mode], strict=True):
                if s is not None:
                    x.append(s)
                    y.append(labels[i])
        result[mode] = {"cut": boundary([x], [y]), "pairs": len(x)}
    return result


def summarize(rows: list[Row]) -> Row:
    full = [j for j, x in enumerate(rows) if x["current"]["n"] >= 5]
    few = [j for j, x in enumerate(rows) if 0 < x["current"]["n"] < 5]
    empty = [j for j, x in enumerate(rows) if x["current"]["n"] == 0]
    out: Row = {"full": full, "few": few, "empty": empty, "rows": rows, "summary": {}}
    for mode in ("current", "H5", *METHODS):
        vals = [x[mode] for x in rows]
        stats: Row = {}
        if full:
            stats = {k: mean(vals[j][k] for j in full) for k in ("precision", "recall", "ndcg")}
            stats["first"] = mean(
                int(bool(vals[j]["grades"]) and vals[j]["grades"][0] >= 2) for j in full
            )
            stats["delta_95"] = interval(
                [vals[j]["precision"] - rows[j]["current"]["precision"] for j in full]
            )
        stats["few_hits"] = sum(g >= 2 for j in few for g in vals[j]["grades"])
        stats["few_extra"] = sum(g < 2 for j in few for g in vals[j]["grades"])
        stats["empty_false"] = sum(bool(vals[j]["top"]) for j in empty)
        if mode in METHODS:
            stats["stress_false"] = sum(x["stress_false"] for x in vals if x["n"])
        out["summary"][mode] = stats
    return out


def evaluate(pools: list[Row], scores: list[Row], grades: list[list[int]], cuts: Row) -> Row:
    rows = []
    for pool, values, y in zip(pools, scores, grades, strict=True):
        row = {key: metrics(pool[key], y) for key in ("current", "H5")}
        for mode in METHODS:
            selected = accepted(pool["ids"], values[mode], cuts[mode]["cut"])
            row[mode] = metrics(selected[:5], y)
            # Scores and threshold are unchanged after removing all positives.
            row[mode]["stress_false"] = any(y[i] < 2 for i in selected) if row[mode]["n"] else None
        rows.append(row)
    return summarize(rows)


def grades(refs: list[Row], offset: int | None) -> list[list[int]]:
    return [
        [x["labels"][j] if offset is None else x["votes"][j][offset] for x in refs]
        for j in range(len(refs[0]["labels"]))
    ]


def report() -> Row:
    data = read("pools")
    scores = read("scores")
    historic = {}
    fresh = {}
    for name in TASKS:
        root = OLD if name == "older" else NEW
        historic[name] = json.loads((root / "machine.json").read_text())
        fresh[name] = read(name)
        for group in (historic[name], fresh[name]):
            assert [r["hash"] for r in group] == data[name]["hashes"]
            for row in group:
                assert [median(v) for v in row["votes"]] == row["labels"]
                assert all(
                    len(v) == (2 if v[0] == v[1] else 3) and set(v) <= set(range(4))
                    for v in row["votes"]
                )
        assert [p["task"] for p in data[name]["rows"]] == [
            digest(json.dumps(t)) for t in tasks(name)
        ]
        assert all(
            len(p["ids"]) == 20 and set(p["ids"]) <= set(range(len(fresh[name])))
            for p in data[name]["rows"]
        )
    output: Row = {}
    for ref, offset in [("median", None), ("first", 0), ("second", 1)]:
        output[ref] = {}
        for name, other in OTHER.items():
            train = grades(historic[other], offset)
            cuts = fit_cutoffs(data[other]["rows"], scores[other]["scores"], train)
            original = grades(historic[name], offset)
            n = len(original)
            pool = data[name]["rows"]
            sims = scores[name]["scores"]
            output[ref][name] = {
                "trained_on": other,
                "thresholds": cuts,
                "historic": evaluate(pool[:n], sims[:n], original, cuts),
                "fresh": evaluate(pool[n:], sims[n:], grades(fresh[name], offset), cuts),
            }
    return output


if __name__ == "__main__":
    data = report()
    save(ROOT / "report.json", data)
    for name, block in data["median"].items():
        print(name, block["thresholds"])
        for group in ("historic", "fresh"):
            r = block[group]
            print(group, r["full"], r["few"], r["empty"])
            for mode, s in r["summary"].items():
                print(
                    mode,
                    [
                        round(s[k], 3) if k in s else None
                        for k in (
                            "precision",
                            "recall",
                            "ndcg",
                            "first",
                            "few_hits",
                            "few_extra",
                            "empty_false",
                            "stress_false",
                        )
                    ],
                )
