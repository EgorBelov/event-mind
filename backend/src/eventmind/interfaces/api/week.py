"""Одна форма и одно представление плана для обоих клиентов."""
from datetime import datetime
from typing import Annotated

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

from eventmind.application.recommender.week import PreviewWeek
from eventmind.domain.events.availability import Availability, WeekAvailability
from eventmind.domain.events.labels import FORMATS, place, public_text


class FreePeriod(BaseModel):
    start: AwareDatetime
    end: AwareDatetime


Skill = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


class WeekRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    windows: list[FreePeriod] = Field(min_length=1, max_length=7)
    skills: list[Skill] = Field(default_factory=list, max_length=8)
    budget_minutes: int = Field(ge=1, le=10080, strict=True)
    break_minutes: int = Field(default=0, ge=0, le=1440, strict=True)


class WeekCard(BaseModel):
    event_id: int
    title: str
    when: str
    location: str
    reason: str
    source_url: str | None


class WeekResponse(BaseModel):
    detail: str
    steps: list[WeekCard]


def _when(start: datetime, end: datetime, reference: datetime) -> str:
    a, b = start.astimezone(reference.tzinfo), end.astimezone(reference.tzinfo)
    offset = a.strftime("%z")
    zone = "мск"
    if offset != "+0300":
        if offset.endswith("00"):
            zone = f"(мск {int(offset[:3]) - 3:+d} ч)"
        else:
            zone = f"по вашему времени (UTC{offset[:3]}:{offset[3:]})"
    finish = b.strftime("%H:%M" if a.date() == b.date() else "%d.%m.%Y, %H:%M")
    return f"{a:%d.%m.%Y, %H:%M} – {finish} {zone}"


async def weekly_preview(
    user_id: int, request: WeekRequest, use_case: PreviewWeek
) -> WeekResponse:
    availability = WeekAvailability(tuple(Availability(w.start, w.end) for w in request.windows))
    result = await use_case.execute(
        user_id, availability, skills=request.skills,
        budget_minutes=request.budget_minutes, break_minutes=request.break_minutes,
    )
    cards = []
    reference = min(w.start for w in availability.windows)
    for step in result.steps:
        event = step.event
        assert event.id is not None and event.start_at and event.end_at
        link = event.source_url or ""
        cards.append(WeekCard(
            event_id=event.id, title=public_text(event.title, "Встреча"),
            when=_when(event.start_at, event.end_at, reference),
            location=" · ".join(filter(None, (FORMATS.get(event.format), place(event.city)))),
            reason=step.reason,
            source_url=link if link.startswith(("https://", "http://")) else None,
        ))
    return WeekResponse(detail=result.detail, steps=cards)
