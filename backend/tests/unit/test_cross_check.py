import json

import pytest
from eval.feed.admission import measure, ordered, stats
from eval.feed.collect import ROOT
from eval.feed.cross_check import inputs, labels, orders, separation

from eventmind.application.recommender.utility import Verdict


@pytest.mark.parametrize(
    "mode,expected", [("feed", "goal one goal two"), ("task", "query"), ("search", "query")]
)
def test_query_is_independent_of_previous_goals(mode: str, expected: str) -> None:
    data = {
        "mode": mode,
        "profile": {"goals": ["goal one", "goal two"]},
        "query": "query",
        "events": {"2": "second", "1": "first"},
    }
    body = json.dumps([["system", json.dumps(data)], {}])
    assert inputs(body, 2) == (expected, ["first", "second"])
    with pytest.raises(ValueError):
        inputs(body, 3)


def test_sorting_cannot_reinstate_rejected_events() -> None:
    result = orders([3, 5, 7, 9], [7, 3, 9], [1, 2, 1, 0])
    assert result["local"] == [5, 3, 7]
    assert result["rerank"] == [7, 3, 9]
    assert orders([], [], [])["local"] == []
    assert separation([2, 1, 1], [True, True, False]) == 0.75
    assert separation([1], [True]) is None


def test_replay_published_cross_scores_without_provider_or_model() -> None:
    report = json.loads((ROOT / "cross_check.json").read_text())["output"]
    count = 0
    for split in ("dev", "test"):
        data = json.loads((ROOT / f"utility_{split}.json").read_text())["output"]
        for key, control in data.items():
            group = report[f"{split}_{key}"]
            rows = group["rows"]
            assert stats(rows) == group["summary"]
            for i, (row, original) in enumerate(zip(rows, control["rows"], strict=True)):
                assert row["name"] == original["name"]
                pool = original["pool"]
                truth = labels(split, key, i)
                flash = ordered(pool, Verdict(grades=original["votes"]))
                for method, order in orders(pool, flash, row["logits"]).items():
                    assert measure(order, original, truth) == row["scores"][method]
                assert row["auc"] == separation(row["logits"], [truth[j] >= 2 for j in pool])
                count += 1
    assert count == 136
