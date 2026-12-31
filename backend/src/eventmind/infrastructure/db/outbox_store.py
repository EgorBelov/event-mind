"""Короткие транзакции. Номер попытки защищает от запоздалого обработчика."""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from eventmind.application.ports.outbox import OutboxMessage
from eventmind.infrastructure.db.models import OutboxModel as Row

LEASE = timedelta(minutes=5)
MAX_ATTEMPTS = 3


class SqlAlchemyOutboxStore:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def recover(self) -> None:
        async with self._session_factory.begin() as s:
            # После начала сетевой отправки повтор небезопасен.
            await s.execute(
                update(Row)
                .where(Row.status == "sending", Row.available_at <= func.now())
                .values(status="uncertain", error="delivery_timeout")
            )
            await s.execute(
                update(Row)
                .where(
                    Row.status == "reserved",
                    Row.available_at <= func.now(),
                    Row.attempt >= MAX_ATTEMPTS,
                )
                .values(status="failed", error="reservation_timeout")
            )

    async def claim(self) -> OutboxMessage | None:
        async with self._session_factory.begin() as s:
            row = await s.scalar(
                select(Row)
                .where(
                    Row.status.in_(("pending", "reserved")),
                    Row.attempt < MAX_ATTEMPTS,
                    or_(Row.available_at.is_(None), Row.available_at <= func.now()),
                )
                .order_by(Row.id)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if row is None:
                return None
            row.attempt += 1
            row.status = "reserved"
            row.available_at = func.now() + LEASE
            return OutboxMessage(
                row.id, row.event_type, dict(row.payload), row.created_at, row.attempt
            )

    async def begin_send(self, message: OutboxMessage) -> bool:
        async with self._session_factory.begin() as s:
            claimed = await s.scalar(
                update(Row)
                .where(
                    Row.id == message.id,
                    Row.attempt == message.attempt,
                    Row.status == "reserved",
                    Row.available_at > func.now(),
                )
                .values(status="sending", available_at=func.now() + LEASE)
                .returning(Row.id)
            )
            return claimed is not None

    async def finish(
        self, message: OutboxMessage, *, error: str | None = None, retry: bool = False
    ) -> bool:
        status = "processed" if error is None else "uncertain"
        if retry and error:
            status = "pending" if message.attempt < MAX_ATTEMPTS else "failed"
        async with self._session_factory.begin() as s:
            done = await s.scalar(
                update(Row)
                .where(
                    Row.id == message.id,
                    Row.attempt == message.attempt,
                    Row.status == "sending",
                    Row.available_at > func.now(),
                )
                .values(
                    status=status,
                    error=error,
                    processed_at=func.now() if not error else None,
                    available_at=func.now() + timedelta(minutes=message.attempt)
                    if status == "pending"
                    else None,
                )
                .returning(Row.id)
            )
            return done is not None
