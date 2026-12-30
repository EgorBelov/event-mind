"""Recalculate the published metrics without an API key, source texts or model."""

import json
from statistics import mean, median

from eval.feed.collect import ROOT, profiles
from eval.feed.compare import metrics


def verify() -> None:
    refs = json.loads((ROOT / "machine.json").read_text())
    assert len(refs) == 50 and len({r["hash"] for r in refs}) == 50
    for r in refs:
        assert len(r["votes"]) == len(profiles)
        for group in r["votes"]:
            assert len(group) == (2 if group[0] == group[1] else 3)
            assert all(0 <= v <= 3 for v in group)
        assert [median(group) for group in r["votes"]] == r["labels"]
    for path in ("report.json", "center.json"):
        data = json.loads((ROOT / path).read_text())
        for name, result in data["results"].items():
            values = []
            assert len(result["profiles"]) == len(profiles)
            for i, row in enumerate(result["profiles"]):
                assert all(0 <= k < len(refs) for k in row["top"])
                score = metrics(row["top"], [r["labels"][i] for r in refs])
                assert score == {k: row[k] for k in score}
                if score["n"] >= 5:
                    values.append(score)
            assert {
                k: mean(x[k] for x in values) for k in ("precision", "recall", "ndcg")
            } == result["full"]
            print(name, result["full"])


if __name__ == "__main__":
    verify()
