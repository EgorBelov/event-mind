"""Redis-реализация порта `Cache`."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from eventmind.application.ports.cache import SessionBusy
from eventmind.infrastructure.redis import RedisClient


class RedisCache:
    def __init__(self, client: RedisClient) -> None:
        self._client = client

    async def get(self, key: str) -> str | None:
        value = await self._client.get(key)
        return value if value is None else str(value)

    async def set(self, key: str, value: str, *, ttl_seconds: int | None = None) -> None:
        await self._client.set(key, value, ex=ttl_seconds)

    async def reserve(self, key: str, value: str, *, ttl_seconds: int) -> bool:
        return bool(await self._client.set(key, value, nx=True, ex=ttl_seconds))

    async def delete(self, key: str) -> None:
        await self._client.delete(key)

    @asynccontextmanager
    async def exclusive(self, key: str) -> AsyncIterator[None]:
        # У каждого запроса свой token. Освобождение проверяет владельца в Redis.
        lock = self._client.lock(key, timeout=600, blocking_timeout=2, thread_local=False)
        if not await lock.acquire():
            raise SessionBusy
        try:
            # Прервать зависший ход до истечения аренды даже при нескольких LLM-вызовах.
            async with asyncio.timeout(570):
                yield
        finally:
            await lock.release()
