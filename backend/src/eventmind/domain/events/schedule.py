"""Границы показа. Смещение фиксируется на дату события, без зависимости от TZ сервера."""
from datetime import datetime, timedelta

GRACE = timedelta(hours=6)
DAY = timedelta(days=1)


def visible_until(
    start_at: datetime | None, end_at: datetime | None, date_only: bool
) -> datetime | None:
    if end_at is not None:
        return end_at
    if start_at is None:
        return None
    return start_at + (DAY if date_only else GRACE)
