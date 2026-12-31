"""Integration: транзакционный outbox + диспетчеризация OutboxProcessor'ом.

Проверяет ключевую гарантию M1: событие и агрегат пишутся атомарно, а релей
доставляет его в обработчик и помечает processed.
"""
from __future__ import annotations

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from eventmind.application.accounts.email_handlers import make_user_registered_handler
from eventmind.application.outbox.processor import OutboxProcessor
from eventmind.application.ports.email import EmailMessage
from eventmind.domain.accounts.entities import User
from eventmind.domain.accounts.events import UserRegistered
from eventmind.infrastructure.db.models import OutboxModel, UserModel
from eventmind.infrastructure.db.outbox_store import SqlAlchemyOutboxStore
from eventmind.infrastructure.db.uow import SqlAlchemyUnitOfWork
from eventmind.infrastructure.email.renderer import Jinja2EmailRenderer

pytestmark = pytest.mark.usefixtures("clean_tables")


class _RecordingChannel:
    def __init__(self) -> None:
        self.sent: list[EmailMessage] = []

    async def send(self, message: EmailMessage) -> None:
        self.sent.append(message)


async def _count(session_factory: async_sessionmaker, model: type) -> int:
    async with session_factory() as session:
        result = await session.execute(select(func.count()).select_from(model))
        return int(result.scalar_one())


async def test_commit_writes_user_and_outbox_atomically(
    session_factory: async_sessionmaker,
) -> None:
    uow = SqlAlchemyUnitOfWork(session_factory)
    async with uow:
        user = await uow.users.add(User(email="a@b.com", password_hash="x"))
        assert user.id is not None
        uow.add_event(
            UserRegistered(user_id=user.id, email="a@b.com", verification_token="raw-1")
        )
        await uow.commit()

    assert await _count(session_factory, UserModel) == 1
    assert await _count(session_factory, OutboxModel) == 1


async def test_rollback_on_error_leaves_nothing(
    session_factory: async_sessionmaker,
) -> None:
    uow = SqlAlchemyUnitOfWork(session_factory)
    with pytest.raises(RuntimeError):
        async with uow:
            await uow.users.add(User(email="x@y.com", password_hash="x"))
            uow.add_event(
                UserRegistered(user_id=1, email="x@y.com", verification_token="raw")
            )
            raise RuntimeError("boom before commit")

    assert await _count(session_factory, UserModel) == 0
    assert await _count(session_factory, OutboxModel) == 0


async def test_processor_dispatches_and_marks_processed(
    settings, session_factory: async_sessionmaker
) -> None:
    # засеять событие через UoW
    uow = SqlAlchemyUnitOfWork(session_factory)
    async with uow:
        user = await uow.users.add(User(email="proc@b.com", password_hash="x"))
        uow.add_event(
            UserRegistered(
                user_id=user.id, email="proc@b.com", verification_token="raw-xyz"  # type: ignore[arg-type]
            )
        )
        await uow.commit()

    channel = _RecordingChannel()
    renderer = Jinja2EmailRenderer(settings.public_web_url)
    store = SqlAlchemyOutboxStore(session_factory)
    handler = make_user_registered_handler(channel, renderer, settings.public_web_url)
    processor = OutboxProcessor(store, {"user.registered": handler})

    processed = await processor.process_pending()
    assert processed == 1
    assert len(channel.sent) == 1
    msg = channel.sent[0]
    assert msg.to == "proc@b.com"
    assert "verify-email#token=raw-xyz" in msg.html

    # повторный прогон — уже нечего обрабатывать (идемпотентность пометки)
    assert await processor.process_pending() == 0


async def _pending(sf: async_sessionmaker) -> None:
    async with sf.begin() as s:
        s.add(OutboxModel(event_type="test", payload={}))


async def _expire(sf: async_sessionmaker) -> None:
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import update

    async with sf.begin() as s:
        await s.execute(
            update(OutboxModel).values(available_at=datetime.now(UTC) - timedelta(days=1))
        )


async def test_two_workers_send_once(session_factory: async_sessionmaker) -> None:
    import asyncio

    await _pending(session_factory)
    calls = []

    async def send(payload: dict[str, object]) -> None:
        calls.append(payload)
        await asyncio.sleep(0.05)

    workers = [
        OutboxProcessor(SqlAlchemyOutboxStore(session_factory), {"test": send}) for _ in range(2)
    ]
    results = await asyncio.gather(*(w.process_pending() for w in workers))
    assert sum(results) == 1 and calls == [{}]


async def test_outbox_fencing_and_ambiguous_result(session_factory: async_sessionmaker) -> None:
    await _pending(session_factory)
    store = SqlAlchemyOutboxStore(session_factory)
    old = await store.claim()
    assert old is not None
    await _expire(session_factory)
    new = await store.claim()
    assert new is not None and new.attempt == old.attempt + 1
    assert not await store.begin_send(old)
    assert await store.begin_send(new)
    assert not await store.finish(old)
    await _expire(session_factory)
    await store.recover()
    assert not await store.finish(new)
    assert await store.claim() is None
    async with session_factory() as s:
        assert await s.scalar(select(OutboxModel.status)) == "uncertain"


@pytest.mark.parametrize("connected", [True, False])
async def test_retry_only_before_sending(
    session_factory: async_sessionmaker, connected: bool
) -> None:
    from eventmind.application.ports.email import EmailNotSent

    await _pending(session_factory)
    calls = []

    async def send(payload: dict[str, object]) -> None:
        calls.append(payload)
        if connected:
            raise TimeoutError("after send")
        raise EmailNotSent()

    worker = OutboxProcessor(SqlAlchemyOutboxStore(session_factory), {"test": send})
    for _ in range(4):
        assert await worker.process_pending() == 0
        await _expire(session_factory)
    assert len(calls) == (1 if connected else 3)
    async with session_factory() as s:
        assert await s.scalar(select(OutboxModel.status)) == (
            "uncertain" if connected else "failed"
        )
