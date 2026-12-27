"""Общий фильтр свободного времени для веба и Telegram."""
from pydantic import AwareDatetime

from eventmind.domain.events.availability import Availability


def availability(
    available_from: AwareDatetime | None = None,
    available_to: AwareDatetime | None = None,
) -> Availability | None:
    if available_from is None and available_to is None:
        return None
    if available_from is None or available_to is None:
        raise ValueError("Укажите начало и конец свободного времени")
    return Availability(available_from, available_to)
