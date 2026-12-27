"""Одна задача не меняет долгосрочную модель пользователя."""
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest
from eval.agent.world import USER_ID, FixedClock, World

from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.snapshots import read_decision
from eventmind.application.recommender.use_cases import (
    GetRecommendations,
    IntentUnavailable,
    RecordInteraction,
)
from eventmind.domain.events.availability import Availability
from eventmind.domain.events.entities import Event
from eventmind.domain.recommender.intent import rank_intent
from eventmind.domain.recommender.scoring import EventFeatures, UserContext
from eventmind.domain.recommender.weights import ScoringWeights
from eventmind.infrastructure.embedding.minilm import SentenceTransformerEmbeddingProvider

NOW = datetime(2030, 5, 1, tzinfo=UTC)
EVENT = Event(
    id=1, source="fixture", title="Занятие", topics=["python"], description="",
    level="middle", date="2030-05-01", start_at=NOW + timedelta(hours=1),
    end_at=NOW + timedelta(hours=2), city="any", format="online", embedding=[1.0, 0.0],
)


def test_close_match_uses_profile_with_limited_influence() -> None:
    plain = EventFeatures(1, embedding=[1.0, 0.0])
    events = [
        plain, replace(plain, id=2, topics=["python"], embedding=[0.99, 0.1]),
        replace(plain, id=3, topics=["python"], embedding=[0.7, 0.7]),
        replace(plain, id=4, topics=["python"], embedding=[0.1, 0.9]),
        replace(plain, id=5, topics=["go", "python"]), replace(plain, id=6, embedding=None),
        replace(plain, id=7, embedding=[float("nan"), 1.0]),
    ]
    user = UserContext(topics={"python"}, topic_weights={"go": -6})
    assert list(rank_intent(user, events, [1.0, 0.0])) == [2, 1, 3]
    assert list(rank_intent(UserContext(), events, [1.0, 0.0])) == [1, 5, 2, 3]
    assert list(rank_intent(user, events, [0.0, 1.0])) == [4, 3]
    for event in events:
        event.series_slug = "same"
    assert list(rank_intent(user, events, [1.0, 0.0])) == [2]


async def test_task_window_snapshot_and_replacement() -> None:
    other = replace(EVENT, event_type="workshop")
    world = World([
        EVENT, replace(other, id=2, embedding=[0.9, 0.1]),
        replace(other, id=3, embedding=[0.0, 1.0], quality_score=10),
        replace(other, id=4, end_at=NOW + timedelta(hours=4)),
    ], now=NOW)
    world.user.embedding = [0.0, 1.0]
    before = deepcopy(world.user)
    clock, weights = FixedClock(NOW), ScoringWeights()
    model = Mock(dimension=2, embed_once=AsyncMock(return_value=[1.0, 0.0]))
    feed = GetRecommendations(
        world.uow, world, HybridRanker(), world.cache, clock,
        RecommenderConfig(result_limit=1), weights, encoder=model,
    )
    general = await feed.execute(USER_ID)
    assert general[0].event_id == 3
    task = "Разовый запрос"
    items = await feed.execute(
        USER_ID, intent=task, availability=Availability(NOW, NOW + timedelta(hours=3)),
    )
    model.embed_once.assert_awaited_once_with(task)
    assert items[0].event_id == 1
    assert await feed.execute(USER_ID) == general
    assert world.user == before and task not in str(world.cache.data)
    version = items[0].feed_id
    decision = await read_decision(world.cache, USER_ID, version, 1)
    assert decision and decision.reasons == items[0].reasons
    assert "запросу" in " ".join(decision.reasons)
    assert await read_decision(world.cache, USER_ID + 1, version, 1) is None
    record = RecordInteraction(world.uow, world.cache, clock, weights)
    await record.execute(USER_ID, 1, "hide", reason="practice", scope="event")
    result = await feed.replacement(USER_ID, 1, version)
    assert result.item and result.item.event_id == 2
    await record.execute(USER_ID, 2, "save")
    assert (await feed.replacement(USER_ID, 1, version)).item is None


async def test_bad_encoder_never_returns_general_feed_as_a_match() -> None:
    world = World([EVENT], now=NOW)
    model = Mock(dimension=2, embed_once=AsyncMock(side_effect=[
        RuntimeError("private"), [0.0, 0.0], [1.0], [0.0, float("inf")],
    ]))
    feed = GetRecommendations(
        world.uow, world, HybridRanker(), world.cache, FixedClock(NOW),
        RecommenderConfig(), ScoringWeights(), encoder=model,
    )
    for invalid in (" ", "x" * 501):
        with pytest.raises(ValueError):
            await feed.execute(USER_ID, intent=invalid)
    for _ in range(4):
        with pytest.raises(IntentUnavailable):
            await feed.execute(USER_ID, intent="Новая тема")
    assert not world.cache.data
    assert await feed.execute(USER_ID)


async def test_query_is_not_kept_in_the_encoder_cache() -> None:
    encoder = Mock()
    encoder.encode.return_value = [[1.0, 0.0]]
    provider = SentenceTransformerEmbeddingProvider(encoder_factory=lambda: encoder, dimension=2)
    for _ in range(2):
        assert await provider.embed_once("Задача") == [1.0, 0.0]
    assert encoder.encode.call_count == 2


async def test_new_topic_ignores_bonuses_and_keeps_exclusions_on_replacement() -> None:
    plain = replace(EVENT, topics=["redis"])
    familiar = replace(plain, id=2, topics=["redis", "python"], embedding=[0.99, 0.1])
    world = World([
        plain, familiar, replace(plain, id=3, topics=["redis", "go"]),
        replace(familiar, id=4, event_type="workshop"),
        replace(plain, id=5, event_type="workshop"),
    ], now=NOW)
    world.user.profile.interests = ["python"]
    world.user.profile.anti_interests = ["go"]
    world.user.profile.skill_gaps = ["python"]
    world.user.preferred_format = "online"
    clock, weights = FixedClock(NOW), ScoringWeights()
    feed = GetRecommendations(
        world.uow, world, HybridRanker(), world.cache, clock, RecommenderConfig(result_limit=1),
        weights, encoder=Mock(dimension=2, embed_once=AsyncMock(return_value=[1.0, 0.0])),
    )
    assert (await feed.execute(USER_ID, intent="Запрос"))[0].event_id == 2
    result = await feed.execute(USER_ID, intent="Запрос", new_topic=True)
    assert result[0].event_id == 1 and len(result[0].reasons) == 1
    record = RecordInteraction(world.uow, world.cache, clock, weights)
    await record.execute(USER_ID, 1, "hide", reason="practice", scope="event")
    swap = await feed.replacement(USER_ID, 1, result[0].feed_id)
    assert swap.item and swap.item.event_id == 5
    await record.execute(USER_ID, 5, "save")
    assert (await feed.execute(USER_ID, intent="Запрос", new_topic=True))[0].event_id == 2
    with pytest.raises(ValueError):
        await feed.execute(USER_ID, new_topic=True)


@pytest.mark.parametrize("new_topic", [False, True])
async def test_task_limit_reserved_for_eligible_events(new_topic: bool) -> None:
    world = World([
        replace(EVENT, topics=["excluded"]),
        replace(EVENT, id=2, embedding=None),
        replace(EVENT, id=3, embedding=[0.99, 0.1]),
        replace(EVENT, id=4, embedding=[0.9, 0.2]),
    ], now=NOW)
    world.user.profile.anti_interests = ["excluded"]
    feed = GetRecommendations(
        world.uow, world, HybridRanker(), world.cache, FixedClock(NOW),
        RecommenderConfig(candidate_limit=2, result_limit=2), ScoringWeights(),
        encoder=Mock(dimension=2, embed_once=AsyncMock(return_value=[1.0, 0.0])),
    )
    items = await feed.execute(USER_ID, intent="Ускорить поиск", new_topic=new_topic)
    assert [item.event_id for item in items] == [3, 4]
