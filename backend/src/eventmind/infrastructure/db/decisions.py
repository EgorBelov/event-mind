"""Результат записывается той же транзакцией, что и изменение аккаунта."""

from datetime import timedelta

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from eventmind.application.ports.decisions import PendingAction, StaleProposal
from eventmind.infrastructure.db.models import AgentDecisionModel as Row

VERSION = 1


async def decide(s: AsyncSession, user_id: int, pending: PendingAction, approve: bool) -> None:
    changed = await s.scalar(
        update(Row)
        .where(
            Row.user_id == user_id,
            Row.action_id == pending.id,
            Row.version == VERSION,
            Row.approved.is_(None),
            Row.expires_at > func.clock_timestamp(),
            Row.fingerprint == pending.fingerprint(),
        )
        .values(approved=approve, result=pending.reply(approve))
        .returning(Row.action_id)
    )
    if changed is None:
        raise StaleProposal()


class SqlDecisions:
    def __init__(self, factory: async_sessionmaker[AsyncSession]) -> None:
        self._factory = factory

    async def propose(self, user_id: int, pending: PendingAction, ttl: int) -> None:
        async with self._factory.begin() as s:
            await s.execute(delete(Row).where(Row.user_id == user_id, Row.approved.is_(None)))
            s.add(
                Row(
                    user_id=user_id,
                    action_id=pending.id,
                    version=VERSION,
                    fingerprint=pending.fingerprint(),
                    expires_at=func.now() + timedelta(seconds=ttl),
                )
            )

    async def decline(self, user_id: int, pending: PendingAction) -> None:
        async with self._factory.begin() as s:
            await decide(s, user_id, pending, False)

    async def result(self, user_id: int, action_id: str, approve: bool) -> str | None:
        async with self._factory() as s:
            return await s.scalar(
                select(Row.result).where(
                    Row.user_id == user_id,
                    Row.action_id == action_id,
                    Row.approved.is_(approve),
                    Row.expires_at > func.now(),
                    Row.version == VERSION,
                )
            )

    async def reset(self, user_id: int) -> None:
        async with self._factory.begin() as s:
            await s.execute(delete(Row).where(Row.user_id == user_id))

    async def purge(self) -> None:
        async with self._factory.begin() as s:
            await s.execute(delete(Row).where(Row.expires_at <= func.now()))
