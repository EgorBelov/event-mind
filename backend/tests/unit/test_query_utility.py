import asyncio
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from eval.agent.world import USER_ID, FixedClock, World
from eval.feed.boundaries import BASE
from eval.feed.compare import NOW
from pydantic import ValidationError

from eventmind.application.ports.llm import StructuredResult
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import GetRecommendations
from eventmind.application.recommender.utility import QueryUtility, Verdict, messages, select
from eventmind.application.search.config import SearchConfig
from eventmind.application.search.schemas import SearchFilters
from eventmind.application.search.use_cases import NlSearch
from eventmind.domain.events.availability import Availability
from eventmind.domain.recommender.user_model import UserProfile
from eventmind.domain.recommender.weights import ScoringWeights


def answers(**grades: int) -> Mock:
    value = StructuredResult(Verdict(grades=grades), "deepseek:deepseek-v4-flash")
    return Mock(structured_output_result=AsyncMock(return_value=value))


def test_exact_keys_and_strict_scale() -> None:
    for grades in ({"1": -1}, {"1": True}, {"1": 4}, {"1": 1.5}):
        with pytest.raises(ValidationError):
            Verdict.model_validate({"grades": grades})
    with pytest.raises(ValueError):
        select([BASE], Verdict(grades={"2": 3}))
    with pytest.raises(ValueError):
        select([BASE, BASE], Verdict(grades={"1": 2}))


def test_task_excludes_profile_and_history() -> None:
    user = UserProfile(45, goals=["Давняя цель"], about="Личные данные")
    event = replace(BASE, meaning={"original": "Исходное описание"})
    stats = {"old": (4.0, 1.0)}
    msg = messages("task", [event], user, stats, "Новый запрос")
    body = json.loads(msg[1].content)
    assert body["profile"] == {} and body["events"] == {"1": "Исходное описание"}
    feed = messages("feed", [event], user, stats)
    assert "Давняя цель" in feed[1].content and "old" in feed[1].content
    assert "Личные данные" not in feed[1].content


async def test_cache_is_content_bound_and_keeps_no_raw_query() -> None:
    world = World([BASE], now=NOW)
    llm = answers(**{"1": 3})
    rank = QueryUtility(llm, world.cache)
    assert await rank.evaluate("task", [BASE], "Задача") == {1: 1.0}
    assert await rank.evaluate("task", [replace(BASE, id=22)], "Задача") == {22: 1.0}
    assert "Задача" not in str(world.cache.data)
    llm.structured_output_result.assert_awaited_once()
    await rank.evaluate("task", [replace(BASE, description="Иное")], "Задача")
    await rank.evaluate("search", [BASE], "Задача")
    assert llm.structured_output_result.await_count == 3


async def test_search_does_not_relax_a_negative_verdict_or_change_date_only_results() -> None:
    world = World([BASE, replace(BASE, id=2, format="offline")], now=NOW)
    llm = answers(**{"1": 0})
    llm.structured_output = AsyncMock(return_value=SearchFilters(format="online", topics=["first"]))
    search = NlSearch(llm, world, FixedClock(NOW), config=SearchConfig(review_filtered=True),
                      utility=QueryUtility(llm, world.cache))
    result = await search.execute("По теме онлайн")
    assert not result.results and not result.relaxed
    llm.structured_output.return_value = SearchFilters(format="online")
    assert (await search.execute("Онлайн")).results == [BASE]
    llm.structured_output_result.assert_awaited_once()


async def test_rare_task_keeps_hard_limits_and_falls_back_on_failure() -> None:
    world = World([
        BASE, replace(BASE, id=2, embedding=[0.0], series_slug="series"),
        replace(BASE, id=3, embedding=[0.0], series_slug="series"),
        replace(BASE, id=4, topics=["blocked"]), replace(BASE, id=5, end_at=None),
    ], now=NOW)
    world.user.profile.anti_interests = ["blocked"]
    llm = answers(**{"1": 0, "2": 3, "3": 2})
    utility = QueryUtility(llm, world.cache)
    uc = GetRecommendations(
        world.uow, world, HybridRanker(), world.cache, FixedClock(NOW),
        RecommenderConfig(), ScoringWeights(), utility=utility,
        encoder=Mock(dimension=1, embed_once=AsyncMock(return_value=[1.0])),
    )
    general = await uc.execute(USER_ID)
    llm.structured_output_result.assert_not_awaited()
    window = Availability(NOW, BASE.end_at)
    task = await uc.execute(USER_ID, intent="Редкий запрос", availability=window)
    assert [r.event_id for r in task] == [2]
    assert await uc.execute(USER_ID) == general
    assert not world.user.interactions
    for error in (RuntimeError("down"), TimeoutError()):
        llm.structured_output_result.side_effect = error
        fallback = await uc.execute(USER_ID, intent="Другой запрос", availability=window)
        assert [x.event_id for x in fallback] == [1]


async def test_timeout_and_incomplete_batches_not_cached() -> None:
    world = World([BASE], now=NOW)
    llm = answers()
    utility = QueryUtility(llm, world.cache, timeout=0.01)
    assert await utility.evaluate("task", [BASE], "Запрос") is None

    async def stalled(*args, **kwargs):
        await asyncio.sleep(10)

    llm.structured_output_result.side_effect = stalled
    assert await utility.evaluate("task", [BASE], "Зависание") is None
    assert set(world.cache.data.values()) == {"failed", "pending"}
    assert llm.structured_output_result.await_count == 2


async def test_offline_search_does_not_repeat_the_failure() -> None:
    world = World([BASE], now=NOW)
    llm = AsyncMock()
    llm.structured_output.side_effect = TimeoutError()
    embedding = Mock(embed_text=AsyncMock(return_value=[1.0]))
    search = NlSearch(llm, world, FixedClock(NOW), world.cache, embedding, SearchConfig(hyde=True),
                      utility=QueryUtility(llm, world.cache))
    assert (await search.execute(BASE.title)).results == [BASE]
    llm.complete.assert_not_awaited()
    llm.structured_output_result.assert_not_awaited()


async def test_city_labels_work_for_both_persisted_forms() -> None:
    world = World([replace(BASE, city=city, id=i+1, format="offline")
                   for i, city in enumerate(("irkutsk", "иркутск", "other"))], now=NOW)
    llm = AsyncMock()
    llm.structured_output.return_value = SearchFilters(city="Иркутск")
    search = NlSearch(llm, world, FixedClock(NOW))
    found = await search.execute("В Иркутске")
    assert [e.id for e in found.results] == [1, 2]


@pytest.mark.parametrize("grade", [0, 3])
async def test_concurrent_misses_share_only_grades(grade: int) -> None:
    cache = World([], now=NOW).cache
    llm = answers(**{"1": grade})

    async def delayed(*args, **kwargs):
        await asyncio.sleep(0.03)
        return llm.structured_output_result.return_value

    llm.structured_output_result.side_effect = delayed
    results = await asyncio.gather(*(
        QueryUtility(llm, cache).evaluate("task", [replace(BASE, id=i)], "Задача")
        for i in range(1, 13)
    ))
    assert results == [{i: 1.0} if grade else {} for i in range(1, 13)]
    assert llm.structured_output_result.await_count == 1


async def test_failure_does_not_trigger_paid_retries_or_cache_empty_results() -> None:
    cache = World([], now=NOW).cache
    llm = answers()
    llm.structured_output_result.side_effect = RuntimeError("offline")
    results = await asyncio.gather(*(
        QueryUtility(llm, cache).evaluate("search", [BASE], "Запрос") for _ in range(12)
    ))
    assert results == [None] * 12
    llm.structured_output_result.assert_awaited_once()
    broken = Mock(get=AsyncMock(side_effect=ConnectionError()))
    assert await QueryUtility(llm, broken).evaluate("task", [BASE], "Запрос") is None
    llm.structured_output_result.assert_awaited_once()


async def test_cancelling_waiter_does_not_cancel_owner() -> None:
    cache = World([], now=NOW).cache
    llm = answers(**{"1": 3})
    started, release = asyncio.Event(), asyncio.Event()

    async def delayed(*args, **kwargs):
        started.set()
        await release.wait()
        return llm.structured_output_result.return_value

    llm.structured_output_result.side_effect = delayed
    owner = asyncio.create_task(QueryUtility(llm, cache).evaluate("task", [BASE], "Цель"))
    await asyncio.wait_for(started.wait(), 1)
    waiter = asyncio.create_task(QueryUtility(llm, cache).evaluate("task", [BASE], "Цель"))
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    release.set()
    assert await owner == {1: 1.0}
    llm.structured_output_result.assert_awaited_once()


async def test_cancelled_owner_leaves_bounded_wait_and_unrelated_packets_work() -> None:
    cache = World([], now=NOW).cache
    llm = answers(**{"1": 3})
    started = asyncio.Event()

    async def stalled(*args, **kwargs):
        started.set()
        await asyncio.sleep(10)

    llm.structured_output_result.side_effect = stalled
    owner = asyncio.create_task(QueryUtility(llm, cache).evaluate("task", [BASE], "Цель"))
    await asyncio.wait_for(started.wait(), 1)
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    llm.structured_output_result.side_effect = None
    other = QueryUtility(llm, cache, timeout=0.05)
    assert await other.evaluate("task", [BASE], "Другая цель") == {1: 1.0}
    assert await asyncio.wait_for(other.evaluate("task", [BASE], "Цель"), 1) is None
    assert llm.structured_output_result.await_count == 2
