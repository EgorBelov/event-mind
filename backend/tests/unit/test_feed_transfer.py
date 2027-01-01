import json
from statistics import median

from eval.feed.collect import ROOT
from eval.feed.request_check import grade
from eval.feed.transfer_check import CASES, digest
from eval.feed.utility_check import summary


def test_transfer_metrics_replay_from_frozen_votes() -> None:
    raw = (ROOT / "transfer_blind.json").read_text()
    blind = json.loads(raw)
    run = json.loads((ROOT / "transfer_rank.json").read_text())
    assert digest(raw) == run["blind"]
    assert digest(json.dumps(CASES)) == blind["cases"]
    refs = blind["votes"]
    assert len(refs) == len({row["hash"] for row in refs}) == 45
    for row in refs:
        assert len(row["labels"]) == len(CASES)
        for votes, label in zip(row["votes"], row["labels"], strict=True):
            assert len(votes) == (2 if votes[0] == votes[1] else 3)
            assert label == median(votes)
    for mode in ("feed", "switch"):
        group = run["output"][mode]
        assert len(group["rows"]) == len(CASES)
        assert summary(group["rows"]) == group["summary"]
        for i, row in enumerate(group["rows"]):
            current = [ref["labels"][i] for ref in refs]
            previous = i ^ 1 if mode == "switch" else i
            excluded = set([j for j, r in enumerate(refs) if r["labels"][previous] >= 2][:2])
            pool = row["pool"]
            assert not excluded.intersection(pool)
            assert row["name"] == f"{mode}/{i}"
            assert len(pool) == len(set(pool)) <= 20
            for metrics in row["scores"].values():
                assert set(metrics["top"]) <= set(pool)
                assert metrics == grade(metrics["top"], current, excluded) | {
                    "size": metrics["size"]
                }
