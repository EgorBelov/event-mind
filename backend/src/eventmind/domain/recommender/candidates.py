"""Общий бюджет отбора для SQL-адаптера и симулятора."""
from collections.abc import Sequence


def merge_candidates(
    primary: Sequence[int], topical: Sequence[int], pending: Sequence[int], *, limit: int
) -> list[int]:
    """Резерв для тем и новых событий. Свободное место переходит основной выдаче.

    Порядок внутри источников важен. Пересечение списков занимает одно место.
    """
    if limit <= 0:
        return []
    topics = topical[:max(1, limit // 5)]
    fresh = pending[:max(1, limit // 10)]
    # Даже с бюджетом в две карточки сохраняем место основному источнику.
    ordered = dict.fromkeys([*topics, *primary[:1], *fresh, *primary, *topical, *pending])
    return list(ordered)[:limit]
