"""Порт `Cache` — типизированный доступ к Redis (TTL, инвалидация).

Для изменяемых сессий требуется взаимное исключение между процессами.
"""
from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from typing import Protocol


class Cache(Protocol):
    async def get(self, key: str) -> str | None: ...
    async def set(self, key: str, value: str, *, ttl_seconds: int | None = None) -> None: ...
    async def delete(self, key: str) -> None: ...


class SessionBusy(Exception):
    """Другой запрос уже изменяет диалог этого пользователя."""


class SessionCache(Cache, Protocol):
    def exclusive(self, key: str) -> AbstractAsyncContextManager[None]: ...


class AssessmentCache(Cache, Protocol):
    async def reserve(self, key: str, value: str, *, ttl_seconds: int) -> bool:
        """Атомарно занять отсутствующий ключ до записи результата или истечения срока."""
        ...
