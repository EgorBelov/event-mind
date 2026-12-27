"""Одинаковые границы для ленты и всех способов поиска."""
from datetime import datetime

from sqlalchemy import and_, or_
from sqlalchemy.sql.elements import ColumnElement

from eventmind.domain.events.schedule import DAY, GRACE
from eventmind.infrastructure.db.models import EventModel


def upcoming(now: datetime) -> ColumnElement[bool]:
    # Сравниваем с константами, чтобы сохранить возможность индексного поиска.
    return or_(
        EventModel.end_at > now,
        and_(
            EventModel.end_at.is_(None),
            or_(
                EventModel.start_at.is_(None),
                and_(EventModel.date_only, EventModel.start_at > now - DAY),
                EventModel.start_at > now - GRACE,
            ),
        ),
    )
