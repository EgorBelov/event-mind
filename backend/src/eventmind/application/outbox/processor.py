"""Обработчик писем. Автоповтор допустим только при доказанном отсутствии отправки."""
from __future__ import annotations

from collections.abc import Awaitable, Callable

import structlog

from eventmind.application.ports.email import EmailNotSent
from eventmind.application.ports.outbox import OutboxMessage, OutboxStore

EventHandler = Callable[[dict[str, object]], Awaitable[None]]

_logger = structlog.get_logger("eventmind.outbox")


class OutboxProcessor:
    def __init__(self, store: OutboxStore, handlers: dict[str, EventHandler]) -> None:
        self._store = store
        self._handlers = handlers

    async def process_pending(self, limit: int = 100) -> int:
        """Обработать пачку событий. Возвращает число успешно обработанных."""
        await self._store.recover()
        processed = 0
        for _ in range(limit):
            message = await self._store.claim()
            if message is None:
                break
            if await self._store.begin_send(message) and await self._handle(message):
                processed += 1
        return processed

    async def _handle(self, message: OutboxMessage) -> bool:
        handler = self._handlers.get(message.event_type)
        if handler is None:
            _logger.warning("outbox_no_handler", event_type=message.event_type, id=message.id)
            await self._store.finish(message, error="missing_handler", retry=True)
            return False
        try:
            await handler(message.payload)
        except Exception as exc:
            error = type(exc).__name__
            _logger.error("outbox_handler_failed", id=message.id, error=error)
            await self._store.finish(message, error=error, retry=isinstance(exc, EmailNotSent))
            return False
        return await self._store.finish(message)
