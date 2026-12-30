"""Recompute H3 without inference, keys or source material."""

import json
from hashlib import sha256
from math import isfinite
from statistics import mean, median
from typing import Any

import numpy as np

from eval.feed.calibration import cross_fit
from eval.feed.collect import ROOT, profiles
from eval.feed.compare import metrics
from eval.feed.pairs import REVISION


def order(scores: list[float], *, gate: bool) -> list[int]:
    if not all(map(isfinite, scores)):
        raise ValueError("Non-finite score")
    ids = [i for i, x in enumerate(scores) if not gate or x > 0]
    return sorted(ids, key=lambda i: (-scores[i], i))[:5]


def interval(deltas: list[float]) -> list[float]:
    # The same profile is drawn for both arms. Never sample individual ranks.
    rng = np.random.default_rng(2026)
    draws = rng.choice(deltas, (20000, len(deltas))).mean(axis=1)
    return list(np.quantile(draws, [0.025, 0.975]).round(6).tolist())


def report() -> dict[str, Any]:
    rows = json.loads((ROOT / "machine.json").read_text())
    pairs = json.loads((ROOT / "pairs.json").read_text())
    if (
        pairs["revision"] != REVISION
        or pairs["hashes"] != [r["hash"] for r in rows]
        or pairs["goals"] != [sha256(goal.encode()).hexdigest() for goal, _ in profiles]
    ):
        raise ValueError("Input drift")
    baseline = json.loads((ROOT / "report.json").read_text())["results"]
    tops = {key: [x["top"] for x in vals["profiles"]] for key, vals in baseline.items()}
    cost = {}
    for mode in ("H3", "original"):
        if any(len(x["scores"]) != len(rows) for x in pairs[mode]):
            raise ValueError("Missing score")
        cost[mode] = {
            "median_ms": median(x["ms"] for x in pairs[mode]),
            "truncated": sum(len(x["truncated"]) for x in pairs[mode]),
        }
        for gate in (True, False):
            tops[mode if gate else mode + "_order"] = [
                order(x["scores"], gate=gate) for x in pairs[mode]
            ]
    out: dict[str, Any] = {"cost": cost}
    for ref, offset in [("median", None), ("first", 0), ("second", 1)]:
        grades = [
            [r["labels"][j] if offset is None else r["votes"][j][offset] for r in rows]
            for j in range(len(profiles))
        ]
        estimates = cross_fit(pairs, grades)
        tops["H4_order"] = [order(scores, gate=False) for scores in estimates]
        tops["H4"] = [
            [i for i in ids if scores[i] >= 0.5]
            for ids, scores in zip(tops["H4_order"], estimates, strict=True)
        ]
        out.setdefault("calibration", {})[ref] = estimates
        out[ref] = {}
        for arm, rankings in tops.items():
            if len(rankings) != len(profiles):
                raise ValueError("Missing goal")
            scores = []
            for j, top in enumerate(rankings):
                labels = grades[j]
                scores.append(metrics(top, labels))
            full = [i for i, s in enumerate(scores) if s["n"] >= 5]
            summary = {k: mean(scores[i][k] for i in full) for k in ("precision", "recall", "ndcg")}
            out[ref][arm] = {"full": full, "mean": summary, "profiles": scores}
            if arm != "current":
                control = out[ref]["current"]["profiles"]
                out[ref][arm]["paired_delta_precision_95"] = interval(
                    [scores[i]["precision"] - control[i]["precision"] for i in full]
                )
    return out


if __name__ == "__main__":
    data = report()
    (ROOT / "pair_report.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data["cost"])
    for k, v in data["median"].items():
        print(k, v["mean"], [(x["n"], x["grades"]) for x in v["profiles"]])
