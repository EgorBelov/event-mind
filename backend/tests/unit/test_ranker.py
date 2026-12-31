"""Unit: HybridRanker — взвешивание, порядок, anti-flood, детерминизм."""
from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

from eventmind.application.recommender.ranker import HybridRanker
from eventmind.domain.recommender.scoring import EventFeatures, UserContext

NOW = datetime(2026, 7, 10, 12, 0, tzinfo=UTC)


def _rng() -> random.Random:
    return random.Random(42)


def test_higher_quality_and_cosine_ranks_first() -> None:
    user = UserContext(embedding=[1.0, 0.0])
    events = [
        EventFeatures(id=1, embedding=[1.0, 0.0], quality_score=9, start_at=NOW),
        EventFeatures(id=2, embedding=[0.0, 1.0], quality_score=2, start_at=NOW),
    ]
    ranked = HybridRanker().rank(user, events, {}, now=NOW, rng=_rng())
    assert ranked[0].event_id == 1
    assert ranked[0].score > ranked[1].score
    # breakdown содержит все компоненты
    assert set(ranked[0].breakdown) == {
        "rule", "cosine", "bayesian", "skill_gap", "quality", "hype", "freshness"
    }


def test_empty_events_returns_empty() -> None:
    assert HybridRanker().rank(UserContext(), [], {}, now=NOW, rng=_rng()) == []


def test_deterministic_with_seeded_rng() -> None:
    user = UserContext(embedding=[1.0, 0.0])
    events = [
        EventFeatures(id=i, embedding=[1.0, 0.0], topics=["backend"], quality_score=5, start_at=NOW)
        for i in range(1, 6)
    ]
    stats = {"backend": (10.0, 1.0)}
    a = HybridRanker().rank(user, events, stats, now=NOW, rng=random.Random(1))
    b = HybridRanker().rank(user, events, stats, now=NOW, rng=random.Random(1))
    assert [x.event_id for x in a] == [x.event_id for x in b]


def test_series_anti_flood_applied_in_ranking() -> None:
    user = UserContext(embedding=[1.0, 0.0])
    events = [
        EventFeatures(id=1, embedding=[1.0, 0.0], series_slug="py",
                      start_at=NOW + timedelta(days=40), quality_score=9),
        EventFeatures(id=2, embedding=[1.0, 0.0], series_slug="py",
                      start_at=NOW + timedelta(days=2), quality_score=3),
    ]
    ranked = HybridRanker().rank(user, events, {}, now=NOW, rng=_rng())
    ids = [r.event_id for r in ranked]
    # из серии остаётся один выпуск (ближайший к now)
    assert ids == [2]


def test_limit_respected() -> None:
    user = UserContext(embedding=[1.0, 0.0])
    events = [EventFeatures(id=i, embedding=[1.0, 0.0], start_at=NOW) for i in range(1, 11)]
    ranked = HybridRanker().rank(user, events, {}, now=NOW, limit=3, rng=_rng())
    assert len(ranked) == 3


def test_rules_have_stable_ties_and_keep_best_event_in_series() -> None:
    user = UserContext(topics={"backend"})
    events = [
        EventFeatures(id=5, start_at=None),
        EventFeatures(id=4, start_at=NOW),
        EventFeatures(id=3, start_at=NOW),
        EventFeatures(id=2, start_at=NOW, series_slug="py", quality_score=10),
        EventFeatures(id=1, start_at=NOW + timedelta(days=1), series_slug="py",
                      topics=["backend"]),
    ]
    ranker = HybridRanker(strategy="rules")
    for candidates in (events, list(reversed(events))):
        ranked = ranker.rank(user, candidates, {"backend": (1, 2)}, now=NOW)
        assert [row.event_id for row in ranked] == [1, 3, 4, 5]
        assert ranked[0].breakdown == {"rule": 2.0}


def test_focused_prioritizes_goals_and_explains_actual_score() -> None:
    ranker = HybridRanker(strategy="focused")
    user = UserContext(topics={"backend"}, skill_gaps={"airflow"}, embedding=[1, 0],
                       topic_weights={"ads": -6}, city="moscow", preferred_format="online")
    stats = {"ads": (200, 1)}
    events = [
        EventFeatures(id=1, topics=["ads"], hype_score=10, quality_score=10),
        EventFeatures(id=2, topics=["backend"], quality_score=10),
        EventFeatures(id=3, topics=["backend"], tech_stack=["Airflow"],
                      embedding=[1, 0], format="online"),
    ]
    ranked = ranker.rank(user, events, stats, now=NOW)
    assert [row.event_id for row in ranked] == [3, 2, 1]
    assert ranked == ranker.rank(user, events[::-1], stats, now=NOW, rng=_rng())
    assert ranked[-1].score < 0
    assert ranked[1].breakdown["cosine"] == 0
    assert ranked[0].breakdown == ranker.explain(user, events[2], stats, now=NOW)
    assert set(ranked[0].breakdown) == {"interest", "skill_gap", "cosine", "preferences"}
    assert 0 < ranked[0].score <= 1


def test_order_explains_mmr_moves_separately_from_series_compaction() -> None:
    from eventmind.domain.recommender.weights import ScoringWeights

    events = [
        EventFeatures(id=1, embedding=[1.0, 0.0], quality_score=10, series_slug="go"),
        EventFeatures(id=2, embedding=[1.0, 0.0], quality_score=9),
        EventFeatures(id=3, embedding=[0.0, 1.0], quality_score=8, series_slug="go"),
    ]
    ranker = HybridRanker(ScoringWeights(mmr_lambda=0.1))
    first, second = ranker.rank(UserContext(), events, {}, now=NOW)
    assert [first.event_id, second.event_id] == [1, 2]
    assert "серии" in first.order_reasons[0]
    assert "чередовать разные темы" in second.order_reasons[0]
    assert "убрали повторы" in second.order_reasons[1]
    assert ranker.rank(UserContext(), events[:1], {}, now=NOW)[0].order_reasons == []


def test_cancel_only_save_restores_cold_ranking_and_explanation() -> None:
    from eventmind.domain.recommender.bayesian import apply_feedback

    saved = apply_feedback(1, 1, None, "save", now=NOW)
    undone = apply_feedback(*saved, NOW, "save", -1, now=NOW + timedelta(days=1))
    stats = {"a": undone, "b": undone}
    user = UserContext(topics={"a"})
    events = [EventFeatures(id=i, topics=[t]) for i, t in enumerate(("a", "c"), 1)]
    ranker = HybridRanker()
    cold = ranker.rank(user, events, {}, now=NOW)
    for seed in range(3):
        assert ranker.rank(user, events, stats, now=NOW, rng=random.Random(seed)) == cold
    assert ranker.explain(user, events[0], stats, now=NOW)["bayesian"] == 0
    # Взаимно уравновешенные сигналы всё ещё несут информацию.
    stats["b"] = (3, 3)
    assert ranker.explain(user, events[0], stats, now=NOW)["bayesian"] > 0
