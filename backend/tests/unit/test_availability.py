from datetime import UTC, datetime, timedelta

import pytest

from eventmind.domain.events.availability import Availability
from eventmind.interfaces.bot.formatting import format_event_date, parse_free_time


def test_free_time_compares_exact_intervals_in_different_zones() -> None:
    start, end = parse_free_time("16.06.2027 18:00 21:00")
    window = Availability(start, end)
    a, b = datetime(2027, 6, 16, 15, tzinfo=UTC), datetime(2027, 6, 16, 18, tzinfo=UTC)
    delta = timedelta(seconds=1)
    assert window.fits(a, b, now=a, date_only=False)
    assert not window.fits(a, b, now=a + delta, date_only=False)
    assert not window.fits(a, b, now=a, date_only=True)
    for begin, finish in [(None, b), (a, None), (a, a), (a, b + delta), (a - delta, b)]:
        assert not window.fits(begin, finish, now=a - delta, date_only=False)
    assert format_event_date(
        {"start_at": a.isoformat(), "end_at": b.isoformat(), "time_precision": "time"}
    ) == "16 июня 2027, 18:00 – 21:00 мск"


@pytest.mark.parametrize("text", ["", "31.02.2027 08:00 10:00", "16.06.2027 10:00 09:00"])
def test_bot_requires_a_real_day_and_later_finish(text: str) -> None:
    with pytest.raises(ValueError):
        parse_free_time(text)


def test_bot_settings_display_the_same_moscow_time_as_feed() -> None:
    from eventmind.interfaces.bot.formatting import render_settings

    text = render_settings(
        {"quiet_hours_start": 23, "quiet_hours_end": 8, "digest_frequency": "unknown"}, None
    )
    assert "02:00–11:00 мск" in text
    assert "unknown" not in text
