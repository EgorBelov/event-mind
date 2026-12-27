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
