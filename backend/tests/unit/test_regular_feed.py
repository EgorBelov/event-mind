"""Приёмка ленты учитывает пропуски и нарушения за пределами пятёрки."""
import json
from statistics import median

import pytest
from eval.feed.regular import summarize
from eval.feed.regular_labels import CASES, LABELS


def test_regular_population_and_blind_votes() -> None:
    refs = json.loads(LABELS.read_text())
    assert len({r["hash"] for r in refs}) == len(refs) == 50
    for *_, history in CASES:
        assert len(set(history)) == len(history) == 3
        assert set(history) <= set(range(len(refs)))
    for row in refs:
        assert len(row["votes"]) == len(CASES)
        for votes, grade in zip(row["votes"], row["labels"], strict=True):
            assert set(votes) <= set(range(4))
            assert len(votes) == (2 if votes[0] == votes[1] else 3)
            assert median(votes) == grade


def test_filtered_labels_and_short_feed() -> None:
    row = summarize([[0, 1], [1]], [3, 2, 2, 2, 2, 3], {5})
    assert row["n"] == 5
    assert row["precision"] == pytest.approx(0.3)
    assert row["recall"] == pytest.approx(0.3)
    assert row["first"] == 1
    assert row["missed"] == [2, 3, 4]
    assert row["overlap"] == 0.2
    assert row["violations"] == 0


def test_empty_and_forbidden_beyond_first_five() -> None:
    row = summarize([[], list(range(6))], [0, 0, 0, 0, 0, 3], {5})
    assert row["n"] == 0 and row["recall"] is None and row["ndcg"] is None
    assert row["violations"] == 1
    assert row["precision"] == row["first"] == 0


async def test_exclusion_uses_profile_codes_before_candidate_limit() -> None:
    from datetime import timedelta

    from eval.agent.world import World
    from eval.feed.compare import NOW

    from eventmind.domain.events.entities import Event

    events = [
        Event(id=i, title="Встреча", source="test", start_at=NOW + timedelta(days=1),
              description="", format="online", city="any", level="any", date="",
              tech_stack=[tech], topics=[topic], quality_score=10 - i)
        for i, (tech, topic) in enumerate([
            ("  Multi / Word ", "other"), ("", "backend"), ("Multi Word Pro", "other")
        ], 1)
    ]
    chosen = await World(events, now=NOW).generate(
        user_embedding=None, city=None, limit=1, now=NOW,
        excluded_topics=("multi_word", "серверная_разработка"),
    )
    assert [e.id for e in chosen] == [3]


def test_switch_report_pairs_and_blind_votes() -> None:
    from eval.feed.collect import ROOT
    from eval.feed.switch_labels import CASES, LABELS

    votes = json.loads(LABELS.read_text())
    assert len({v["hash"] for v in votes}) == len(votes) == 48
    for v in votes:
        assert len(v["votes"]) == len(CASES)
        for grades, label in zip(v["votes"], v["labels"], strict=True):
            assert len(grades) == (2 if grades[0] == grades[1] else 3)
            assert set(grades) <= set(range(4)) and label == median(grades)
    for name in ("switch_report.json", "switch_devoxx.json"):
        results = json.loads((ROOT / name).read_text())
        for j, case in enumerate(CASES):
            assert case[:3] == CASES[j ^ 1][:3]
            paired = results["paired"]["profiles"][j]
            changed = results["switch"]["profiles"][j]
            assert paired["excluded"] == changed["excluded"] == changed["history"]
            assert paired["n"] == changed["n"]
            if not changed["history"]:
                assert paired["top"] == changed["top"]
            for result in results.values():
                row = result["profiles"][j]
                assert len(row["top"]) == 20
                assert not row["violations"]
                assert all(not set(ids).intersection(row["excluded"]) for ids in row["top"])
