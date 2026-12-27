"""Разовая подборка по задаче для обоих клиентов."""
from dataclasses import asdict

from pydantic import BaseModel, ConfigDict, Field

from eventmind.application.recommender.use_cases import GetRecommendations, IntentUnavailable
from eventmind.domain.events.availability import Availability
from eventmind.interfaces.api.errors import ApiError
from eventmind.interfaces.api.schemas import RecommendationResponse


class TaskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: str = Field(min_length=1, max_length=500)
    new_topic: bool = Field(False, strict=True)


async def task_feed(
    user_id: int, payload: TaskRequest, window: Availability | None, use_case: GetRecommendations,
) -> list[RecommendationResponse]:
    try:
        items = await use_case.execute(
            user_id, availability=window, intent=payload.task, new_topic=payload.new_topic,
        )
    except IntentUnavailable:
        raise ApiError(
            503, "task_unavailable",
            "Сейчас не получается подобрать встречи по задаче. Попробуйте открыть общую ленту.",
        ) from None
    return [RecommendationResponse(**asdict(item)) for item in items]
