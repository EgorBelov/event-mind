"""Разовая задача задаёт тему. Влияние постоянных предпочтений ограничено."""
from __future__ import annotations

import math

from eventmind.domain.recommender.scoring import (
    EventFeatures,
    UserContext,
    cosine_similarity,
    interest_score,
    preference_score,
    skill_gap_score,
)

MIN_SIMILARITY = 0.30


def intent_components(
    user: UserContext, event: EventFeatures, similarity: float,
) -> dict[str, float] | None:
    if not math.isfinite(similarity) or similarity < MIN_SIMILARITY:
        return None
    interest = interest_score(user, event)
    if interest < 0:
        return None
    return {
        "intent": float(similarity),  # pgvector возвращает float32, снимок хранится в JSON.
        "interest": 0.05 * interest,
        "skill_gap": 0.025 * skill_gap_score(user, event),
        "preferences": 0.025 * preference_score(user, event),
    }


def rank_intent(
    user: UserContext, events: list[EventFeatures], query: list[float],
) -> dict[int, dict[str, float]]:
    """Лучшее совпадение в каждой серии. При равенстве решает номер события."""
    matches = []
    for event in events:
        parts = intent_components(user, event, cosine_similarity(query, event.embedding))
        if parts is not None:
            matches.append((event, parts))
    matches.sort(key=lambda pair: (-sum(pair[1].values()), pair[0].id))
    seen: set[str] = set()
    ranked = {}
    for event, parts in matches:
        if event.series_slug:
            if event.series_slug in seen:
                continue
            seen.add(event.series_slug)
        ranked[event.id] = parts
    return ranked
