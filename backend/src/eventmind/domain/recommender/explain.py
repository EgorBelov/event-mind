"""Объяснение «почему рекомендовано» — детерминированно, по тем же признакам,
что использует ранкер (темы, семантическая близость, формат, город, качество,
дата). LLM здесь не участвует: причины не выдумываются, а выводятся из модели
пользователя и признаков события.

Два уровня (P1 №11):
- `explain_match` — человеческие причины («темы из ваших интересов: Go»);
- `contributions` — вклад каждой компоненты гибридного скоринга в итоговый
  балл события (доля от суммы модулей): то, что реально подняло событие.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from eventmind.domain.events.taxonomy import city_label, topic_title
from eventmind.domain.recommender.scoring import (
    EventFeatures,
    RankingStrategy,
    UserContext,
    cosine_similarity,
    skill_gap_matches,
)

# Пороги близости для мультиязычных sentence-энкодеров (MiniLM даёт ~0.2–0.7
# на релевантных парах) — эвристика для формулировки, не для ранжирования.
VERY_CLOSE = 0.6
CLOSE = 0.4
HIGH_QUALITY = 8
SOON_DAYS = 14


def _titles(codes: set[str]) -> str:
    return ", ".join(topic_title(c) for c in sorted(codes))


def explain_match(
    user: UserContext, event: EventFeatures, *, now: datetime,
    strategy: RankingStrategy = "hybrid", breakdown: Mapping[str, float] | None = None,
) -> list[str]:
    def positive(name: str) -> bool:
        return breakdown is None or breakdown.get(name, 0) > 0

    interest = "interest" if strategy == "focused" else "rule"
    preference = "preferences" if strategy == "focused" else "rule"
    reasons: list[str] = []
    event_topics = set(event.topics)

    common = user.topics & event_topics
    if common and positive(interest):
        reasons.append(f"Темы из ваших интересов: {_titles(common)}")
    disliked = {t for t in event_topics if user.topic_weights.get(t, 0) < 0}
    if disliked and (breakdown is None or breakdown.get(interest, 0) != 0):
        reasons.append(f"Есть тема из «не интересно»: {_titles(disliked)}")

    if strategy != "rules" and positive("cosine") and user.embedding and event.embedding:
        sim = cosine_similarity(user.embedding, event.embedding)
        if sim >= VERY_CLOSE:
            reasons.append("Очень близко по смыслу к вашему профилю и оценкам")
        elif sim >= CLOSE:
            reasons.append("Близко по смыслу к вашему профилю и оценкам")

    gaps = skill_gap_matches(user, event)
    if strategy != "rules" and positive("skill_gap") and gaps:
        reasons.append(f"Нужно для ваших целей: {_titles(gaps)}")

    if positive(preference):
        if user.preferred_format not in (None, "", "any", "unknown") and (
            user.preferred_format == event.format
        ):
            reasons.append(f"Подходящий формат: {event.format}")
        if user.city and user.city not in ("any", "unknown"):
            if user.city == event.city:
                reasons.append(f"В вашем городе: {city_label(event.city)}")
            elif strategy == "focused" and event.format == "online":
                reasons.append("Можно участвовать онлайн из вашего города")
    if strategy == "hybrid":
        if positive("quality") and (event.quality_score or 0) >= HIGH_QUALITY:
            reasons.append(f"Высокая информативность ({event.quality_score}/10)")
        if positive("freshness") and event.start_at is not None:
            days = (event.start_at - now).days
            if 0 <= days <= SOON_DAYS:
                reasons.append("Близкая дата встречи")
    if not reasons:
        if positive("bayesian") and breakdown is not None:
            reasons.append("В расчёте учтены вероятности интереса к темам")
        elif breakdown and any(v > 0 for v in breakdown.values()):
            top = max(breakdown, key=lambda k: breakdown[k])
            reasons.append(f"Основной вклад в подбор — {COMPONENT_LABELS.get(top, top)}")
        else:
            reasons.append("Нет явных совпадений с текущим профилем")
    return reasons


COMPONENT_LABELS: dict[str, str] = {
    "cosine": "смысл",  # близость эмбеддингов профиля/оценок и события
    "rule": "темы, формат, город",
    "interest": "ваши интересы",
    "preferences": "формат и город",
    "bayesian": "вероятность интереса к темам",
    "skill_gap": "ваши цели",
    "quality": "качество",
    "hype": "актуальность",
    "freshness": "дата",
}


@dataclass(frozen=True, slots=True)
class Contribution:
    component: str
    label: str
    value: float  # вклад в балл (со знаком: анти-интерес даёт минус)
    share: float  # |value| / Σ|value|, 0..1


def contributions(breakdown: Mapping[str, float]) -> list[Contribution]:
    """Вклады компонент по убыванию модуля; нулевые отброшены."""
    nonzero = {k: v for k, v in breakdown.items() if abs(v) > 1e-9}
    total = sum(abs(v) for v in nonzero.values())
    if total <= 0:
        return []
    return [
        Contribution(
            component=name,
            label=COMPONENT_LABELS.get(name, name),
            value=round(value, 4),
            share=round(abs(value) / total, 4),
        )
        for name, value in sorted(nonzero.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
    ]
