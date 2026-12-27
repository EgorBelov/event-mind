"""Разовое пожелание к подборке. Не записывается в профиль."""
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class Availability:
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start.utcoffset() is None or self.end.utcoffset() is None:
            raise ValueError("Укажите часовой пояс")
        if self.end <= self.start:
            raise ValueError("Время окончания должно быть позже начала")

    def fits(
        self, start: datetime | None, end: datetime | None, *, date_only: bool, now: datetime
    ) -> bool:
        return (
            not date_only and start is not None and end is not None
            and max(self.start, now) <= start < end <= self.end
        )


@dataclass(frozen=True, slots=True)
class WeekAvailability:
    """До семи периодов в пределах семи календарных дней в поясе первого периода."""

    windows: tuple[Availability, ...]

    def __post_init__(self) -> None:
        if not 1 <= len(self.windows) <= 7:
            raise ValueError("Укажите от одного до семи свободных периодов.")
        first = min(w.start for w in self.windows)
        last = max(w.end for w in self.windows).astimezone(first.tzinfo)
        if (last.date() - first.date()).days >= 7:
            raise ValueError("Выберите даты в пределах одной недели.")

    def fits(
        self, start: datetime | None, end: datetime | None, *, date_only: bool, now: datetime
    ) -> bool:
        return any(w.fits(start, end, date_only=date_only, now=now) for w in self.windows)
