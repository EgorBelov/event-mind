"""Read labels only after candidate generation. No external files or inference."""

import json
from statistics import mean, median
from typing import Any

from eval.audit.data import save
from eval.feed.compare import metrics
from eval.feed.pair_report import interval
from eval.fusion.sample import PROFILES, ROOT


def load(name: str) -> Any:
    return json.loads((ROOT / (name + ".json")).read_text())


def summarize(rankings: list[dict[str, Any]], grades: list[list[int]]) -> dict[str, Any]:
    useful = [{i for i, g in enumerate(values) if g >= 2} for values in grades]
    active = [j for j, u in enumerate(useful) if u]
    full = [j for j, u in enumerate(useful) if len(u) >= 5]
    empty = [j for j, u in enumerate(useful) if not u]
    if not full:
        raise ValueError("No profiles with five useful events")
    results: dict[str, Any] = {
        "active": active,
        "full": full,
        "empty": empty,
        "retrieval": {},
        "ranking": {},
    }
    for k in ("10", "20"):
        table: dict[str, Any] = {}
        for source in ("current", "semantic", "union", "merged"):
            pools = [r["retrieval"][k][source] for r in rankings]
            recall = [len(useful[j].intersection(pools[j])) / len(useful[j]) for j in active]
            hits = [min(5, len(useful[j].intersection(pools[j]))) for j in full]
            table[source] = {
                "mean_size": mean(len(p) for p in pools),
                "recall": mean(recall),
                "by_active": recall,
                "ceiling_hits": sum(hits),
                "by_full": hits,
                "interval_vs_current": interval(
                    [x - y for x, y in zip(recall, table["current"]["by_active"], strict=True)]
                )
                if source != "current"
                else None,
            }
        results["retrieval"][k] = table
    for arm in rankings[0]["results"]:
        scores = [metrics(r["results"][arm], g) for r, g in zip(rankings, grades, strict=True)]
        summary = {
            key: mean(scores[j][key] for j in full) for key in ("precision", "recall", "ndcg")
        }
        baseline = [metrics(rankings[j]["results"]["current"], grades[j]) for j in full]
        results["ranking"][arm] = {
            "mean": summary,
            "profiles": scores,
            "first": sum(bool(scores[j]["grades"]) and scores[j]["grades"][0] >= 2 for j in full)
            / len(full),
            "false_feeds": sum(bool(scores[j]["top"]) for j in empty),
            "interval_vs_current": interval(
                [
                    scores[j]["precision"] - base["precision"]
                    for j, base in zip(full, baseline, strict=True)
                ]
            ),
        }
    # Attribute lost slots to the first stage that can no longer fill them.
    ceiling = results["retrieval"]["20"]["merged"]["by_full"]
    ordered = results["ranking"]["fusion"]["profiles"]
    final = results["ranking"]["H5"]["profiles"]
    losses = []
    for j, available in zip(full, ceiling, strict=True):
        hits = sum(g >= 2 for g in ordered[j]["grades"])
        kept = sum(g >= 2 for g in final[j]["grades"])
        assert 0 <= kept <= hits <= available <= 5
        losses.append(
            {
                "profile": j,
                "retrieval": 5 - available,
                "order": available - hits,
                "gate": hits - kept,
                "kept": kept,
            }
        )
    results["slots"] = losses
    return results


def report() -> dict[str, Any]:
    refs = load("machine")
    rankings = load("rankings")
    manifest = load("manifest")
    assert [r["hash"] for r in refs] == [r["hash"] for r in manifest]
    assert len(rankings) == len(PROFILES)
    for r in refs:
        assert len(r["votes"]) == len(PROFILES)
        assert [median(v) for v in r["votes"]] == r["labels"]
        assert all(
            len(v) == (2 if v[0] == v[1] else 3) and set(v) <= set(range(4)) for v in r["votes"]
        )
    assert load("disputes") == [
        {"event": i, "profile": j, "votes": votes, "label": r["labels"][j]}
        for i, r in enumerate(refs)
        for j, votes in enumerate(r["votes"])
        if len(votes) > 2
    ]
    for row in rankings:
        for k, stage in row["retrieval"].items():
            union = set(stage["current"]) | set(stage["semantic"])
            assert sorted(union) == stage["union"] and union <= set(range(len(refs)))
            for key in ("current", "semantic", "merged"):
                assert len(stage[key]) == len(set(stage[key])) == int(k)
            assert set(stage["merged"]) <= union
        for arm, top in row["results"].items():
            assert set(top) <= set(range(len(refs)))
            if arm not in ("current", "H1"):
                assert set(top) <= set(
                    row["retrieval"]["20"]["current" if arm == "current20" else "merged"]
                )
        assert row["results"]["H5"] == (row["results"]["fusion"] if row["passed"] else [])
    out: dict[str, Any] = {
        "disputed": len(load("disputes")),
        "binary_disputed": sum((v[0] >= 2) != (v[1] >= 2) for r in refs for v in r["votes"]),
        "ms": {k: median(r["ms"][k] for r in rankings) for k in rankings[0]["ms"]},
    }
    for ref, offset in [("median", None), ("first", 0), ("second", 1)]:
        grades = [
            [r["labels"][j] if offset is None else r["votes"][j][offset] for r in refs]
            for j in range(len(PROFILES))
        ]
        out[ref] = summarize(rankings, grades)
    return out


if __name__ == "__main__":
    data = report()
    save(ROOT / "report.json", data)
    for k, stage in data["median"]["retrieval"].items():
        print(
            k, [(name, round(row["recall"], 3), row["ceiling_hits"]) for name, row in stage.items()]
        )
    for name, row in data["median"]["ranking"].items():
        print(name, row["mean"], row["false_feeds"])
