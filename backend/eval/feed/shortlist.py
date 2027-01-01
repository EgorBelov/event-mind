"""Paired component ablations. The private snapshot contains all model inputs."""

import json
import sys
from itertools import zip_longest
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from eval.feed.collect import ROOT
from eval.feed.utility_data import Row
from eventmind.domain.recommender.mmr import RankedItem, mmr_rerank
from eventmind.domain.recommender.weights import ScoringWeights

PARTS = ("rule", "cosine", "bayesian", "skill_gap", "quality", "hype", "freshness")
METHODS = ("hybrid", "stable", "subjects", "mean", "profile", "no_mmr", *("no_" + k for k in PARTS))


def components(row: Row, seed: int, method: str) -> dict[int, dict[str, float]]:
    result = {}
    for i, k in enumerate(row["index"]):
        parts = row["parts"][i].copy()
        if method != "mean":
            parts["bayesian"] = row["draws"][seed][i]
        if method == "profile":
            parts["cosine"] = row["profile"][i]
        if method.startswith("no_") and method[3:] in PARTS:
            parts[method[3:]] = 0.0
        result[k] = parts
    return result


def complete(head: list[int], stable: list[int], subjects: list[int]) -> list[int]:
    remaining = set(stable).difference(head)
    left = [i for i in stable if i in remaining]
    right = [i for i in subjects if i in remaining]
    result = list(head)
    for pair in zip_longest(left, right):
        for i in pair:
            if i is not None and i in remaining:
                result.append(i)
                remaining.remove(i)
    return result


def rank(row: Row, seed: int, method: str) -> list[int]:
    parts = components(row, seed, method)
    scores = [RankedItem(k, sum(v.values()), [k]) for k, v in parts.items()]
    scores.sort(key=lambda x: -x.score)
    if method != "no_mmr":
        scores = mmr_rerank(scores, lambda_=ScoringWeights().mmr_lambda)
    return [s.event_id for s in scores]


def evaluate(row: Row) -> Row:
    good = set(row["good"])
    assert len(set(row["index"])) == len(row["index"])
    methods: Row = {}
    missing = good.difference(row["base"])
    missed: Row = {
        str(j): {"score": components(row, 0, "hybrid").get(j), "rank": {}, "inside": {}}
        for j in sorted(missing)
    }
    constant = [k for k in PARTS if len({v[k] for v in components(row, 0, "hybrid").values()}) == 1]
    original = [rank(row, s, "hybrid") for s in range(len(row["draws"]))]
    stable = rank(row, 0, "no_bayesian")
    assert original[0][:20] == row["base"]
    for method in METHODS:
        if method == "hybrid":
            runs = original
        elif method in ("stable", "subjects"):
            subjects = row["subjects"] if method == "subjects" else []
            runs = [complete(order[:5], stable, subjects) for order in original]
            assert all(a[:5] == b[:5] for a, b in zip(original, runs, strict=True))
        else:
            runs = [rank(row, s, method) for s in range(len(row["draws"]))]
        assert all(len(r) == len(row["index"]) and set(r) == set(row["index"]) for r in runs)
        for k, r in missed.items():
            r["rank"][method] = runs[0].index(int(k)) + 1 if int(k) in runs[0] else None
            r["inside"][method] = sum(int(k) in order[:20] for order in runs)
        methods[method] = [len(good.intersection(order[:20])) for order in runs]
    return {
        "n": len(good),
        "before": len(good.difference(row["index"])),
        "constant": constant,
        "missed": missed,
        "hits": methods,
    }


def aggregate(rows: list[Row], method: str) -> Row:
    full = [r for r in rows if r["n"] >= 5]
    few = [r for r in rows if 0 < r["n"] < 5]
    return {
        "hits": round(sum(mean(r["hits"][method]) for r in rows), 4),
        "five": round(sum(mean(int(x >= 5) for x in r["hits"][method]) for r in full), 4),
        "ceiling": round(mean(mean(min(5, x) / 5 for x in r["hits"][method]) for r in full), 4)
        if full
        else None,
        "sparse": round(mean(mean(r["hits"][method]) / r["n"] for r in few), 4) if few else None,
    }


def diagnose(data: Row) -> Row:
    def similarity(a: list[float], b: list[float]) -> float:
        return float(data["similarity"][int(a[0])][int(b[0])])

    # Use the actual MMR with precomputed cosines instead of millions of dot products.
    with patch("eventmind.domain.recommender.mmr.cosine_similarity", similarity):
        rows = [evaluate(r) for r in data["rows"]]
    return {"rows": rows, "summary": {m: aggregate(rows, m) for m in METHODS}}


def run(path: Path) -> None:
    output = {}
    for source in ("transfer", "dev", "test"):
        for mode in ("feed", "switch"):
            name = f"{source}_{mode}"
            out = diagnose(json.loads((path / f"{name}.json").read_text()))
            output[name] = out
            print(name, {k: r["hits"] for k, r in out["summary"].items()}, flush=True)
    (ROOT / "shortlist.json").write_text(json.dumps(output, separators=(",", ":")))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
