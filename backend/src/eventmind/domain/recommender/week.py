"""Предварительный выбор за неделю без сохранения расписания и обучения профиля."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations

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
    eligible.sort(key=lambda i: (-i.score, i.event_id))
    finalists = sorted(eligible[:20], key=lambda i: (i.start, i.event_id))
    plans: list[tuple[WeekOption, ...]] = [(item,) for item in finalists]
    for first, second in combinations(finalists, 2):
        if first.event_id == second.event_id or second.start - first.end < pause:
            continue
        if (first.end - first.start) + (second.end - second.start) > budget:
            continue
        if (first.skills & second.skills and first.level and second.level
                and first.level > second.level):
            continue
        plans.append((first, second))

    def priority(plan: tuple[WeekOption, ...]) -> tuple[int, int, float, tuple[int, ...]]:
        covered = set().union(*(item.skills for item in plan))
        return (-len(covered), len(plan), -sum(i.score for i in plan) / len(plan),
                tuple(i.event_id for i in plan))

    return min(plans, key=priority, default=())
