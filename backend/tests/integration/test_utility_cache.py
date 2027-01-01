import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

from eval.feed.boundaries import BASE

from eventmind.application.ports.llm import StructuredResult
from eventmind.application.recommender.utility import QueryUtility, Verdict
from eventmind.config import Settings
from eventmind.infrastructure.cache.redis_cache import RedisCache
from eventmind.infrastructure.redis import create_redis


async def test_two_redis_clients_share_assessment_and_recover_after_expiry(
    settings: Settings,
) -> None:
    clients = [create_redis(settings), create_redis(settings)]
    try:
        caches = [RedisCache(client) for client in clients]

        async def answer(*args, **kwargs):
            await asyncio.sleep(0.06)
            return StructuredResult(Verdict(grades={"1": 3}), "deepseek:deepseek-v4-flash")

        llm = Mock(structured_output_result=AsyncMock(side_effect=answer))
        results = await asyncio.gather(
            *(
                QueryUtility(llm, caches[i % 2]).evaluate("task", [replace(BASE, id=i)], "Тест")
                for i in range(1, 13)
            )
        )
        assert results == [{i: 1.0} for i in range(1, 13)]
        llm.structured_output_result.assert_awaited_once()
        key = "test:utility:expiry"
        assert await caches[0].reserve(key, "pending", ttl_seconds=1)
        assert not await caches[1].reserve(key, "pending", ttl_seconds=1)
        await asyncio.sleep(1.05)
        assert await caches[1].reserve(key, "pending", ttl_seconds=1)
    finally:
        for client in clients:
            await client.aclose()
