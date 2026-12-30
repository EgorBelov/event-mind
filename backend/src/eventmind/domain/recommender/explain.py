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

from eventmind.domain.events.labels import FORMATS, place, topic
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
    names = [topic(c) for c in sorted(codes)]
    return ", ".join(name for name in names if name and name != "Другая тема")


def explain_match(
    user: UserContext, event: EventFeatures, *, now: datetime,
    strategy: RankingStrategy = "hybrid", breakdown: Mapping[str, float] | None = None,
) -> list[str]:
    def positive(name: str) -> bool:
        return breakdown is None or breakdown.get(name, 0) > 0

    by_task = breakdown is not None and "intent" in breakdown
    separate = by_task or strategy == "focused"
    interest = "interest" if separate else "rule"
    preference = "preferences" if separate else "rule"
    reasons: list[str] = []
    if breakdown and positive("semantic"):
        reasons.append("Содержание встречи близко к вашим интересам")
    if by_task:
        reasons.append("Описание встречи близко по смыслу к вашему запросу")
    event_topics = set(event.topics)

    common = user.topics & event_topics
    if _titles(common) and positive(interest):
        reasons.append(f"Темы из ваших интересов: {_titles(common)}")
    disliked = {t for t in event_topics if user.topic_weights.get(t, 0) < 0}
    if _titles(disliked) and (breakdown is None or breakdown.get(interest, 0) != 0):
        reasons.append(f"Есть тема из «не интересно»: {_titles(disliked)}")

    if strategy != "rules" and positive("cosine") and user.embedding and event.embedding:
        sim = cosine_similarity(user.embedding, event.embedding)
        if sim >= VERY_CLOSE:
            reasons.append("Тема очень похожа на то, что вам интересно")
        elif sim >= CLOSE:
            reasons.append("Тема похожа на то, что вам интересно")

    gaps = skill_gap_matches(user, event)
    if (by_task or strategy != "rules") and positive("skill_gap") and _titles(gaps):
        reasons.append(f"Нужно для ваших целей: {_titles(gaps)}")

    if positive(preference):
        if user.preferred_format in FORMATS and (
            user.preferred_format == event.format
        ):
            reasons.append(f"Подходит по формату — {FORMATS[event.format].lower()}")
        if user.city and user.city not in ("any", "unknown"):
            if user.city == event.city:
                reasons.append(f"В вашем городе — {place(event.city)}")
            elif separate and event.format == "online":
                reasons.append("Можно участвовать онлайн из вашего города")
    if strategy == "hybrid":
        if positive("quality") and (event.quality_score or 0) >= HIGH_QUALITY:
            reasons.append("Организатор подробно описал встречу")
        if positive("freshness") and event.start_at is not None:
            days = (event.start_at - now).days
            if 0 <= days <= SOON_DAYS:
                reasons.append("Близкая дата встречи")
    if not reasons:
        reasons.append("Эта встреча вошла в общую подборку")
    return reasons


COMPONENT_LABELS: dict[str, str] = {
    "semantic": "содержание встречи",
    "intent": "ваш запрос",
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
