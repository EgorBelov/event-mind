"""Use-case'ы доставки: дайджест, планировщик, инбокс, unsubscribe.

Тот же ранкинг рекомендера питает все каналы; рендер — под канал. Выбор
каналов — по `NotificationPreference` + верификации (анти-абьюз). Внешние
каналы (email/telegram) шлются вне транзакции БД: сбой доставки не откатывает
запись in-app инбокса.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import jwt
import structlog

from eventmind.application.notifications.digest import build_digest_message
from eventmind.application.ports.notifications import (
    NotificationChannel,
    NotificationsUnitOfWorkFactory,
)
from eventmind.application.ports.queue import TaskQueue
from eventmind.application.ports.security import Clock, TokenService
from eventmind.application.recommender.use_cases import GetRecommendations
from eventmind.domain.accounts.value_objects import ChannelType
from eventmind.domain.notifications.entities import Notification, NotificationType

_logger = structlog.get_logger("eventmind.notifications")

SEND_DIGEST_TASK = "send_user_digest"
UNSUBSCRIBE_PURPOSE = "unsubscribe"
UNSUBSCRIBE_TTL_SECONDS = 90 * 24 * 3600
DIGEST_SIZE = 5


@dataclass(slots=True)
class DeliveryReport:
    user_id: int
    delivered: list[str] = field(default_factory=list)
    skipped: str | None = None
    defer_seconds: int | None = None


def digest_period(now: datetime, frequency: str) -> str:
    day = now.astimezone(UTC).date()
    if frequency == "weekly":
        day -= timedelta(days=day.weekday())
    return f"{frequency}:{day.isoformat()}"


def in_quiet_hours(hour: int, start: int | None, end: int | None) -> bool:
    """Попадает ли час в тихие часы. Поддерживает переход через полночь (22..7)."""
    if start is None or end is None:
        return False
    if start == end:
        return False
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


class SendUserDigest:
    def __init__(
        self,
        uow_factory: NotificationsUnitOfWorkFactory,
        get_recommendations: GetRecommendations,
        channels: dict[ChannelType, NotificationChannel],
        token_service: TokenService,
        clock: Clock,
        public_web_url: str,
    ) -> None:
        self._uow_factory = uow_factory
        self._get_recommendations = get_recommendations
        self._channels = channels
        self._token_service = token_service
        self._clock = clock
        self._public_web_url = public_web_url.rstrip("/")

    def _unsubscribe_url(self, user_id: int) -> str:
        token = self._token_service.create_purpose_token(
            str(user_id), UNSUBSCRIBE_PURPOSE, ttl_seconds=UNSUBSCRIBE_TTL_SECONDS
        )
        return f"{self._public_web_url}/api/v1/notifications/unsubscribe?token={token}"

    async def execute(self, user_id: int, *, scheduled: str | None = None) -> DeliveryReport:
        now = self._clock.now().astimezone(UTC)
        async with self._uow_factory() as uow:
            ctx = await uow.get_delivery_context(user_id)
            if ctx is None or ctx.digest_frequency == "off":
                return DeliveryReport(user_id, skipped="disabled")
            period = digest_period(now, ctx.digest_frequency)
            if scheduled is not None and scheduled != period:
                return DeliveryReport(user_id, skipped="stale")
            if in_quiet_hours(now.hour, ctx.quiet_hours_start, ctx.quiet_hours_end):
                assert ctx.quiet_hours_end is not None
                end = now.replace(hour=ctx.quiet_hours_end, minute=0, second=0, microsecond=0)
                if end <= now:
                    end += timedelta(days=1)
                delay = int((end - now).total_seconds()) + 1
                return DeliveryReport(user_id, skipped="quiet_hours", defer_seconds=delay)

        items = (await self._get_recommendations.execute(user_id))[:DIGEST_SIZE]
        if not items:
            return DeliveryReport(user_id, skipped="no_items")
        message = build_digest_message(items, unsubscribe_url=self._unsubscribe_url(user_id))
        async with self._uow_factory() as uow:
            current = await uow.get_delivery_context(user_id)
            if current is None or current.digest_frequency != ctx.digest_frequency:
                return DeliveryReport(user_id, skipped="disabled")
            if not await uow.reserve_delivery(user_id, period, "in_app"):
                return DeliveryReport(user_id, skipped="duplicate")
            await uow.add_notification(
                Notification(
                    user_id=user_id,
                    type=NotificationType.DIGEST,
                    title=message.subject,
                    body=message.text,
                    payload={"events": message.items},
                )
            )
            await uow.complete_delivery(user_id, period, "in_app")
            await uow.commit()
            channels_snapshot = list(current.channels)

        report = DeliveryReport(user_id, delivered=["in_app"])
        # Внешние каналы — вне транзакции (сеть).
        for ch in channels_snapshot:
            if not (ch.verified and ch.enabled):
                continue
            channel = self._channels.get(ch.type)
            if channel is None:
                continue
            async with self._uow_factory() as uow:
                latest = await uow.get_delivery_context(user_id)
                check = self._clock.now().astimezone(UTC)
                if (
                    latest is None
                    or ch not in latest.channels
                    or digest_period(check, latest.digest_frequency) != period
                    or in_quiet_hours(check.hour, latest.quiet_hours_start, latest.quiet_hours_end)
                    or (ch.type is ChannelType.EMAIL and not latest.email_enabled)
                    or (ch.type is ChannelType.TELEGRAM and not latest.telegram_enabled)
                ):
                    continue
                if not await uow.reserve_delivery(user_id, period, ch.type.value):
                    continue
                await uow.commit()
            try:
                await channel.send(ch.address, message)
            except Exception as exc:
                _logger.warning("delivery_failed", channel=ch.type.value, error=type(exc).__name__)
                continue
            async with self._uow_factory() as uow:
                await uow.complete_delivery(user_id, period, ch.type.value)
                await uow.commit()
            report.delivered.append(ch.type.value)
        return report


class ScheduleDigests:
    """cron→queue: поставить дайджест каждому пользователю нужной частоты."""

    def __init__(
        self, uow_factory: NotificationsUnitOfWorkFactory, task_queue: TaskQueue, clock: Clock
    ) -> None:
        self._uow_factory = uow_factory
        self._queue = task_queue
        self._clock = clock

    async def execute(self, *, frequency: str) -> int:
        async with self._uow_factory() as uow:
            user_ids = await uow.due_digest_user_ids(frequency=frequency)
        period = digest_period(self._clock.now(), frequency)
        for user_id in user_ids:
            await self._queue.enqueue(SEND_DIGEST_TASK, user_id=user_id, scheduled=period)
        return len(user_ids)


class ListInbox:
    def __init__(self, uow_factory: NotificationsUnitOfWorkFactory) -> None:
        self._uow_factory = uow_factory

    async def execute(
        self, user_id: int, *, limit: int = 30, offset: int = 0
    ) -> tuple[list[Notification], int]:
        async with self._uow_factory() as uow:
            notifications = await uow.list_notifications(user_id, limit=limit, offset=offset)
            unread = await uow.count_unread(user_id)
        return notifications, unread


class MarkNotificationRead:
    def __init__(self, uow_factory: NotificationsUnitOfWorkFactory) -> None:
        self._uow_factory = uow_factory

    async def execute(self, user_id: int, notification_id: int) -> bool:
        async with self._uow_factory() as uow:
            ok = await uow.mark_read(user_id, notification_id)
            await uow.commit()
        return ok


class Unsubscribe:
    """Отписка от email-дайджеста по токену из письма."""

    def __init__(
        self, uow_factory: NotificationsUnitOfWorkFactory, token_service: TokenService
    ) -> None:
        self._uow_factory = uow_factory
        self._token_service = token_service

    async def execute(self, token: str) -> bool:
        try:
            claims = self._token_service.decode(token)
        except jwt.InvalidTokenError:
            return False
        if claims.get("type") != UNSUBSCRIBE_PURPOSE:
            return False
        subject = claims.get("sub")
        if not isinstance(subject, str) or not subject.isdigit():
            return False
        async with self._uow_factory() as uow:
            await uow.set_email_digest_enabled(int(subject), False)
            await uow.commit()
        return True
