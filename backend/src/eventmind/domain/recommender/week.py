"""Предварительный выбор за неделю без сохранения расписания и обучения профиля."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations, product

from eventmind.domain.events.availability import WeekAvailability


@dataclass(frozen=True, slots=True)
class WeekOption:
    event_id: int
    start: datetime
    end: datetime
    skills: frozenset[str]
    score: float
    level: int | None = None


def choose_week(
    options: list[WeekOption], availability: WeekAvailability, *, now: datetime,
    budget_minutes: int, break_minutes: int,
) -> tuple[WeekOption, ...]:
    """Бюджет относится к занятиям. Перерыв проверяется отдельно по часам."""
    budget = timedelta(minutes=budget_minutes)
    pause = timedelta(minutes=break_minutes)
    eligible = [
        item for item in options
        if item.skills and item.end - item.start <= budget
        and availability.fits(item.start, item.end, date_only=False, now=now)
    ]
    if not eligible:
        return ()
    single = min(eligible, key=lambda i: (-len(i.skills), -i.score, i.event_id))
    # Две встречи с одним набором навыков всегда уступят одной. Проверяем
    # пары разных наборов без отсечения редкой цели по индивидуальному баллу.
    groups: dict[frozenset[str], list[WeekOption]] = {}
    for item in eligible:
        groups.setdefault(item.skills, []).append(item)
    best: tuple[WeekOption, ...] = (single,)
    best_count = len(single.skills)
    best_score = single.score
    for left, right in combinations(groups, 2):
        count = len(left | right)
        if count <= len(single.skills) or count < best_count:
            continue
        for a, b in product(groups[left], groups[right]):
            score = (a.score + b.score) / 2
            if count == best_count and score < best_score:
                continue
            first, second = (a, b) if a.start < b.start else (b, a)
            if first.event_id == second.event_id or second.start - first.end < pause:
                continue
            if (first.end - first.start) + (second.end - second.start) > budget:
                continue
            if (left & right and first.level and second.level and first.level > second.level):
                continue
            if (count == best_count and score == best_score
                    and (first.event_id, second.event_id) >= (best[0].event_id, best[1].event_id)):
                continue
            best, best_count, best_score = (first, second), count, score
    return best
