"""Разбор времени из нормализованной даты. Некорректный интервал не создаёт слот."""

import re
from datetime import datetime, timedelta, timezone

# Для городов справочника в поддерживаемом диапазоне лет нет перевода часов.
_CITY_HOURS = {
    "moscow": 3,
    "spb": 3,
    "kazan": 3,
    "nizhny_novgorod": 3,
    "rostov": 3,
    "krasnodar": 3,
    "voronezh": 3,
    "innopolis": 3,
    "sochi": 3,
    "samara": 4,
    "ekb": 5,
    "chelyabinsk": 5,
    "ufa": 5,
    "perm": 5,
    "novosibirsk": 7,
    "tomsk": 7,
    "vladivostok": 10,
}
_TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ](?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d)?"
    r"(?:Z|[+-](?:(?:0\d|1[0-3]):[0-5]\d|14:00))?"
)


def _timestamp(value: str, source: str | None) -> datetime | None:
    if not _TIMESTAMP.fullmatch(value):
        return None
    # Время должно встречаться во входном тексте. В частности, не принимаем
    # дописанное моделью 00:00 для анонса с одной календарной датой.
    if source is not None and not re.search(
        r"(?<!\d)0?" + value[11:16].removeprefix("0") + r"(?!\d)", source
    ):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def parse_schedule(
    date: str, raw_start: str, raw_end: str, city: str, source: str | None
) -> tuple[datetime | None, datetime | None, bool, int | None]:
    if not date:
        return None, None, False, None
    start = _timestamp(raw_start.strip(), source)
    offset = start.utcoffset() if start else None
    if offset is None:
        if city not in _CITY_HOURS:
            start = None  # Местное время без известного пояса не считаем точным.
        offset = timedelta(hours=_CITY_HOURS.get(city, 3))
    zone = timezone(offset)
    minutes = int(offset.total_seconds() // 60)
    if start is None:
        return datetime.fromisoformat(date).replace(tzinfo=zone), None, True, minutes
    start = start.replace(tzinfo=zone)
    end = _timestamp(raw_end.strip(), source)
    if end:
        if end.tzinfo is None:
            end = end.replace(tzinfo=zone)
        if end <= start or end.year > 2035:
            end = None
    return start, end, False, minutes
