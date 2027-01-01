"""Что можно честно пообещать при замене одной карточки."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest
from eval.agent.world import USER_ID, FixedClock, World

from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.snapshots import read_decision
from eventmind.application.recommender.use_cases import GetRecommendations, RecordInteraction
from eventmind.domain.events.entities import Event
from eventmind.domain.recommender.replacement import replacement_reason
from eventmind.domain.recommender.weights import ScoringWeights

NOW = datetime(2030, 5, 1, tzinfo=UTC)
START = NOW + timedelta(hours=15)
END = START + timedelta(hours=1)
ORIGINAL = Event(
    id=1, source="fixture", title="Основы", topics=["python", "backend"], description="",
    level="middle", date="2030-05-01", start_at=START, end_at=END, city="any", format="online",
)
OTHER = replace(ORIGINAL, id=2)


@pytest.mark.parametrize(("reason", "candidate", "text"), [
    ("practice", replace(OTHER, event_type="workshop"), "практикум"),
    ("known", replace(OTHER, level="advanced"), "сложном уровне"),
    ("hard", replace(OTHER, level="any", seniority="junior"), "для начинающих"),
    ("topic", replace(OTHER, topics=["frontend"]), "другая тема"),
    ("time", replace(OTHER, start_at=END, end_at=None), "время другое"),
])
def test_specific_reason(reason: str, candidate: Event, text: str) -> None:
    assert text in (replacement_reason(ORIGINAL, candidate, reason, now=NOW) or "")
    assert replacement_reason(ORIGINAL, OTHER, reason, now=NOW) is None
    assert replacement_reason(ORIGINAL, replace(candidate, topics=[]), reason, now=NOW) is None
    assert replacement_reason(ORIGINAL, ORIGINAL, reason, now=NOW) is None


@pytest.mark.parametrize(("reason", "candidate"), [
    ("practice", replace(OTHER, event_type="lecture", title="Практикум")),
    ("practice", replace(OTHER, event_type="workshop", topics=["go"])),
    ("practice", replace(OTHER, event_type="workshop", start_at=NOW - timedelta(minutes=5))),
    ("known", replace(OTHER, level="unknown")),
    ("hard", replace(OTHER, level="any")),
    ("topic", replace(OTHER, topics=["go", "backend"])),
    ("time", replace(OTHER, start_at=None)),
    ("time", replace(OTHER, start_at=END - timedelta(seconds=1))),
    ("time", replace(OTHER, start_at=START.astimezone(timezone(timedelta(hours=5))))),
    ("time", replace(OTHER, date_only=True, start_at=NOW + timedelta(days=1))),
])
def test_do_not_guess(reason: str, candidate: Event) -> None:
    assert replacement_reason(ORIGINAL, candidate, reason, now=NOW) is None


def test_unknown_level_and_ambiguous_time() -> None:
    harder = replace(OTHER, level="advanced")
    for level in ("unknown", "beginner"):
        assert not replacement_reason(replace(ORIGINAL, level=level), harder, "known", now=NOW)
    date_only = replace(ORIGINAL, date_only=True, start_at=NOW, end_at=None)
    assert not replacement_reason(date_only, OTHER, "time", now=NOW)
    tomorrow = replace(OTHER, start_at=START + timedelta(days=1), end_at=None)
    assert replacement_reason(date_only, tomorrow, "time", now=NOW)


async def test_new_workshop_preferred_and_reason_preserved_until_expiry() -> None:
    world = World([
        replace(ORIGINAL, quality_score=10),
        replace(OTHER, event_type="workshop", quality_score=9),
        replace(OTHER, id=3, event_type="workshop", topics=["python", "go"], quality_score=8),
        replace(OTHER, id=4, event_type="workshop", quality_score=1),
    ], now=NOW)
    world.user.profile.anti_interests = ["go"]
    clock, weights = FixedClock(NOW), ScoringWeights()
    feed = GetRecommendations(
        world.uow, world, HybridRanker(), world.cache, clock,
        RecommenderConfig(result_limit=2), weights,
    )
    items = await feed.execute(USER_ID)
    assert {item.event_id for item in items} == {1, 2}
    version = items[0].feed_id
    record = RecordInteraction(world.uow, world.cache, clock, weights)
    await record.execute(USER_ID, 1, "hide", reason="practice", scope="event")
    result = await feed.replacement(USER_ID, 1, version)
    assert result.item and result.item.event_id == 4
    decision = await read_decision(world.cache, USER_ID, result.item.feed_id, 4)
    assert decision and decision.reasons == result.item.reasons
    assert sum(decision.breakdown.values()) == pytest.approx(result.item.score, abs=0.0001)
    assert (await feed.replacement(USER_ID, 4, version)).item is None
    await record.execute(USER_ID, 4, "save")
    fallback = await feed.replacement(USER_ID, 1, version)
    assert fallback.item and fallback.item.event_id == 2
    await record.execute(USER_ID, 1, "unhide", scope="event")
    assert (await feed.replacement(USER_ID, 1, version)).item is None
    await record.execute(USER_ID, 1, "hide", reason="practice", scope="event")
    world.cache.data.clear()  # Имитируем истечение срока хранения подборки.
    expired = await feed.replacement(USER_ID, 1, version)
    assert expired.item is None and "Обновите ленту" in expired.detail


def test_equivalent_codes_do_not_count_as_a_new_topic() -> None:
    original = replace(ORIGINAL, topics=["k8s"])
    candidate = replace(OTHER, topics=["kubernetes"], event_type="workshop")
    assert replacement_reason(original, candidate, "topic", now=NOW) is None
    assert replacement_reason(original, candidate, "practice", now=NOW)
