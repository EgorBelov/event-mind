"""Порт хранилища outbox для процессора-релея.

Запись в outbox делает `UnitOfWork` (в транзакции агрегата). Чтение и
пометку обрабатывает `OutboxProcessor` (обычно в worker'е) через этот порт.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True, slots=True)
class OutboxMessage:
    id: int
    event_type: str
    payload: dict[str, object]
    created_at: datetime
    attempt: int


class OutboxStore(Protocol):
    async def recover(self) -> None: ...
    async def claim(self) -> OutboxMessage | None: ...
    async def begin_send(self, message: OutboxMessage) -> bool: ...
    async def finish(
        self, message: OutboxMessage, *, error: str | None = None, retry: bool = False
    ) -> bool: ...
