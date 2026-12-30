"""Pydantic-схема нормализованного события (для LLMGateway.structured_output)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class NormalizedEvent(BaseModel):
    """Структура, которую LLM извлекает из сырого события.

    Значения по умолчанию делают схему устойчивой к частичному ответу модели;
    финальную канонизацию/валидацию делает пост-обработка нормализатора.
    """

    title: str = ""
    description: str = ""
    summary: str = Field(
        default="",
        description=(
            "Каноническое описание 2–3 предложениями: о чём событие, для кого, ключевые "
            "темы и технологии. Нейтрально, без дат, цен, адресов и рекламы"
        ),
    )
    format: str = "unknown"
    city: str = "unknown"
    level: str = "unknown"
    date: str = Field(
        default="", description="Начало YYYY-MM-DD или ISO datetime с временем из источника"
    )
    end_at: str = Field(default="", description="Конец ISO datetime, только если указан")
    date_text: str = Field(default="", description="Дословный фрагмент с датой и временем")
    topics: list[str] = Field(default_factory=list)
    event_type: str = "unknown"
    target_audience: str = ""
    tech_stack: list[str] = Field(default_factory=list)
    seniority: str = "any"
    quality_score: int | None = None
    hype_score: int | None = None


class Subject(BaseModel):
    subject: str
    quote: str
    direction: str


class ProfiledEvent(NormalizedEvent):
    subjects: list[Subject] = Field(default_factory=list)
    context: list[str] = Field(default_factory=list)
