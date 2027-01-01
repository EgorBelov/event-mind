"""Ограниченный отбор по вектору или качеству, темам и новым поступлениям."""
from __future__ import annotations

from datetime import datetime, timedelta

from sqlalchemy import ColumnElement, and_, case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from eventmind.domain.events.availability import Availability, WeekAvailability
from eventmind.domain.events.entities import LEVELS, Event, event_level
from eventmind.domain.events.labels import equivalent_codes
from eventmind.domain.recommender.candidates import merge_candidates
from eventmind.infrastructure.db.models import (
    EventModel,
    EventTopicModel,
    InteractionModel,
    TopicModel,
)
from eventmind.infrastructure.db.schedule import upcoming

# Уже оценённое не показываем снова (view — только лог, не исключает).
_EXCLUDING_ACTIONS = ("like", "dislike", "save", "hide")


def event_model_to_entity(m: EventModel, topics: list[str]) -> Event:
    return Event(
        id=m.id,
        source=m.source,
        title=m.title,
        description=m.description,
        format=m.format,
        city=m.city,
        level=m.level,
        date=m.date,
        start_at=m.start_at,
        end_at=m.end_at,
        date_only=m.date_only,
        utc_offset_minutes=m.utc_offset_minutes,
        date_text=m.date_text,
        event_type=m.event_type,
        target_audience=m.target_audience,
        source_url=m.source_url,
        summary=m.summary,
        tech_stack=list(m.tech_stack),
        seniority=m.seniority,
        quality_score=m.quality_score,
        hype_score=m.hype_score,
        series_slug=m.series_slug,
        embedding=list(m.embedding) if m.embedding is not None else None,
        topics=topics,
        meaning=m.meaning,
        created_at=m.created_at,
    )


def _topics(codes: set[str]) -> ColumnElement[bool]:
    return EventModel.id.in_(
        select(EventTopicModel.event_id)
        .join(TopicModel, EventTopicModel.topic_id == TopicModel.id)
        .where(TopicModel.code.in_(codes))
    )


def _technology(codes: set[str]) -> ColumnElement[bool]:
    tech = func.jsonb_array_elements_text(EventModel.tech_stack).column_valued()
    # Эквивалент slugify_code для исходных названий из JSONB.
    normalized = func.btrim(func.regexp_replace(func.lower(tech), r"[\s_/\\,;:]+", "_", "g"), "_")
    return select(1).where(normalized.in_(codes)).exists()


def _replacement(original: Event, reason: str, now: datetime) -> list[ColumnElement[bool]]:
    """Убираем заведомо неподходящие записи. Окончательная проверка в replacement_reason."""
    topics = set(original.topics) - {"any", "unknown", ""}
    common = _topics(equivalent_codes(tuple(topics)))
    filters = [
        EventModel.id != original.id,
        or_(EventModel.start_at.is_(None), EventModel.date_only, EventModel.start_at >= now),
    ]
    if reason == "topic":
        other = select(EventTopicModel.event_id).join(
            TopicModel, EventTopicModel.topic_id == TopicModel.id
        ).where(TopicModel.code.not_in({"any", "unknown", ""}))
        return [*filters, ~common, EventModel.id.in_(other)]
    filters.append(common)
    if reason == "practice":
        filters.append(EventModel.event_type == "workshop")
    elif reason in ("known", "hard"):
        target = 1 if reason == "hard" else (event_level(original) or 0) + 1
        level = func.coalesce(case(LEVELS, value=EventModel.level),
                              case(LEVELS, value=EventModel.seniority))
        filters.append(level == target)
    elif reason == "time" and original.start_at:
        start = original.start_at
        end = start + timedelta(days=1) if original.date_only else original.end_at
        filters.extend([EventModel.date_only.is_(False), EventModel.start_at.isnot(None)])
        if end:
            filters.append(or_(
                EventModel.start_at >= end,
                and_(EventModel.start_at < start, or_(
                    EventModel.end_at.is_(None), EventModel.end_at <= start,
                )),
            ))
    return filters


class PgvectorCandidateGenerator:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def generate(
        self,
        *,
        user_embedding: list[float] | None,
        city: str | None,
        limit: int,
        now: datetime,
        exclude_interacted_by: int | None = None,
        topic_codes: tuple[str, ...] = (),
        only_ids: tuple[int, ...] | None = None,
        excluded_topics: tuple[str, ...] = (),
        require_embedding: bool = False,
        replacement_for: tuple[Event, str] | None = None,
        max_minutes: int | None = None,
        availability: Availability | WeekAvailability | None = None,
    ) -> list[Event]:
        filters = [upcoming(now)]
        if require_embedding:
            filters.append(EventModel.embedding.isnot(None))
        if excluded_topics:
            codes = equivalent_codes(excluded_topics)
            filters.extend([~_topics(codes), ~_technology(codes)])
        if replacement_for:
            filters.extend(_replacement(*replacement_for, now))
        if max_minutes is not None:
            duration = timedelta(minutes=max_minutes)
            filters.append(EventModel.end_at - EventModel.start_at <= duration)
        week = isinstance(availability, WeekAvailability)
        if week and topic_codes:
            wanted = equivalent_codes(topic_codes)
            filters.append(or_(_topics(wanted), _technology(wanted)))
        if only_ids is not None:
            filters.append(EventModel.id.in_(only_ids))
        if availability is not None:
            # До LIMIT каждого источника. NULL сравнения отсекают неизвестные границы.
            windows = (
                (availability,) if isinstance(availability, Availability) else availability.windows
            )
            filters.extend([
                EventModel.date_only.is_(False),
                EventModel.end_at > EventModel.start_at,
                or_(*(and_(
                    EventModel.start_at >= max(window.start, now),
                    EventModel.end_at <= window.end,
                ) for window in windows)),
            ])
        if exclude_interacted_by is not None:
            filters.append(
                EventModel.id.not_in(
                    select(InteractionModel.event_id).where(
                        InteractionModel.user_id == exclude_interacted_by,
                        InteractionModel.action.in_(_EXCLUDING_ACTIONS),
                    )
                )
            )

        if limit <= 0:
            return []
        base = select(EventModel.id).where(*filters).limit(limit)
        quality = (
            EventModel.quality_score.desc().nullslast(),
            EventModel.start_at.asc().nullslast(),
            EventModel.id,
        )
        if user_embedding is not None:
            # Расстояние первым и единственным ключом для индекса pgvector.
            primary = base.where(EventModel.embedding.isnot(None)).order_by(
                EventModel.embedding.cosine_distance(user_embedding)
            )
        else:
            primary = base.order_by(*quality)

        async with self._session_factory() as session:
            primary_ids = (await session.scalars(primary)).all()
            topical_ids: list[int] = []
            if topic_codes:
                topical = base if week else base.where(_topics(set(topic_codes)))
                if city and city not in ("any", "unknown"):
                    local = or_(
                        EventModel.city == city, EventModel.format.in_(("online", "hybrid"))
                    )
                    topical = topical.order_by(local.desc())
                topical_ids = list(await session.scalars(topical.order_by(*quality)))

            pending_ids = []
            if not require_embedding:
                pending = base.where(EventModel.embedding.is_(None)).order_by(
                    EventModel.created_at.desc(), EventModel.id.desc()
                )
                pending_ids = list(await session.scalars(pending))
            ids = merge_candidates(primary_ids, topical_ids, pending_ids, limit=limit)
            if not ids:
                return []
            # Загружаем тяжёлые поля только для финального набора. Повторно
            # исключаем оценки, которые могли появиться между запросами.
            query = select(EventModel).where(*filters, EventModel.id.in_(ids))
            by_id = {event.id: event for event in await session.scalars(query)}
            topic_map = await load_event_topics(session, ids)
            return [
                event_model_to_entity(by_id[eid], topic_map.get(eid, []))
                for eid in ids if eid in by_id
            ]


async def load_event_topics(session: AsyncSession, event_ids: list[int]) -> dict[int, list[str]]:
    """{event_id: [topic codes]} одним запросом."""
    if not event_ids:
        return {}
    rows = await session.execute(
        select(EventTopicModel.event_id, TopicModel.code)
        .join(TopicModel, EventTopicModel.topic_id == TopicModel.id)
        .where(EventTopicModel.event_id.in_(event_ids))
    )
    out: dict[int, list[str]] = {}
    for event_id, code in rows.all():
        out.setdefault(event_id, []).append(code)
    return out
