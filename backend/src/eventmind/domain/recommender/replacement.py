"""Разовая замена скрытого события. Используем только проверяемые признаки каталога."""
from datetime import datetime, timedelta, timezone

from eventmind.domain.events.entities import Event

_MOSCOW = timezone(timedelta(hours=3))
_LEVELS = {"beginner": 1, "junior": 1, "middle": 2, "advanced": 3, "senior": 3}


def _level(event: Event) -> int | None:
    return _LEVELS.get(event.level) or _LEVELS.get(event.seniority or "")


def _other_time(original: Event, candidate: Event) -> bool:
    a, b = original.start_at, candidate.start_at
    if not a or not b or candidate.date_only:
        return False
    if original.date_only:
        # Дату без часов храним как начало местных суток в часовом поясе организатора.
        return b >= a + timedelta(days=1) or (
            candidate.end_at is not None and candidate.end_at <= a
        )
    first, second = (original, b) if a <= b else (candidate, a)
    if first.end_at:
        return min(a, b) < first.end_at <= second
    return a.astimezone(_MOSCOW).date() != b.astimezone(_MOSCOW).date()


def replacement_reason(
    original: Event, candidate: Event, reason: str, *, now: datetime
) -> str | None:
    if candidate.id is None or candidate.id == original.id:
        return None
    if candidate.start_at and not candidate.date_only and candidate.start_at < now:
        return None
    topics = set(original.topics) - {"any", "unknown", ""}
    other = set(candidate.topics) - {"any", "unknown", ""}
    common = topics & other
    if reason == "topic":
        if topics and other and not common:
            return "У этой встречи другая тема."
        return None
    if not common:
        return None
    if reason == "time" and _other_time(original, candidate):
        return "Тема та же, а время другое."
    if reason == "practice" and candidate.event_type == "workshop":
        return "По этой теме есть практикум."
    before, after = _level(original), _level(candidate)
    if reason == "known" and before and after == before + 1:
        return "Здесь ту же тему разбирают на более сложном уровне."
    if reason == "hard" and before != 1 and after == 1:
        return "Это встреча для начинающих по той же теме."
    return None
