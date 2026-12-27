"""Подписи для обоих клиентов, отдельно от полей для фильтров и записи."""
from pydantic import BaseModel, computed_field, field_validator

from eventmind.domain.events.labels import FORMATS, LEVELS, TYPES, place, public_text, topic


class CityResponse(BaseModel):
    city: str | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def city_name(self) -> str:
        return place(self.city)


class EventLabels(BaseModel):
    city: str
    format: str
    event_type: str
    level: str
    topics: list[str]


class EventResponse(BaseModel):
    city: str
    format: str
    event_type: str | None
    topics: list[str]
    title: str
    description: str

    @computed_field  # type: ignore[prop-decorator]
    @property
    def labels(self) -> EventLabels:
        return EventLabels(
            city=place(self.city), format=FORMATS.get(self.format, ""),
            event_type=TYPES.get(self.event_type or "", ""),
            level=LEVELS.get(getattr(self, "level", ""), ""),
            topics=[name for code in self.topics if (name := topic(code))],
        )

    @field_validator("description", "summary", check_fields=False)
    @classmethod
    def readable(cls, value: str | None) -> str | None:
        return public_text(value, "Подробности уточняйте у организатора.") if value else value

    @field_validator("title")
    @classmethod
    def readable_title(cls, value: str) -> str:
        return public_text(value, "Встреча")
