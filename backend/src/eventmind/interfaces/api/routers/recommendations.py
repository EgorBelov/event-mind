"""Роутер рекомендаций (JWT): read-only выдача + feedback (online-обучение).

- `GET  /api/v1/recommendations` — персональная лента (read-only, из кэша).
- `POST /api/v1/interactions`     — like/dislike/save/view: учит модель и
  инвалидирует кэш выдачи пользователя.
- `GET  /api/v1/saved`            — «Сохранённое» (общее с ботом), пагинация.
- `DELETE /api/v1/saved/{id}`     — убрать из сохранённого (откат сигнала).
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from starlette.status import HTTP_404_NOT_FOUND

from eventmind.application.recommender.use_cases import (
    GetRecommendations,
    ListSavedEvents,
    RecordInteraction,
    RemoveSavedEvent,
)
from eventmind.application.recommender.week import PreviewWeek
from eventmind.domain.events.availability import Availability
from eventmind.interfaces.api.availability import availability
from eventmind.interfaces.api.dependencies import (
    CurrentUser,
    get_list_saved_uc,
    get_recommendations_uc,
    get_record_interaction_uc,
    get_remove_saved_uc,
    get_week_preview,
)
from eventmind.interfaces.api.errors import ApiError
from eventmind.interfaces.api.intent import TaskRequest, task_feed
from eventmind.interfaces.api.schemas import (
    EventDetailResponse,
    InteractionRequest,
    MessageResponse,
    RecommendationResponse,
    ReplacementResponse,
    SavedPageResponse,
)
from eventmind.interfaces.api.week import WeekRequest, WeekResponse, weekly_preview

router = APIRouter(prefix="/api/v1", tags=["recommendations"])


@router.get("/recommendations", response_model=list[RecommendationResponse])
async def recommendations(
    current_user: CurrentUser,
    use_case: Annotated[GetRecommendations, Depends(get_recommendations_uc)],
    window: Annotated[Availability | None, Depends(availability)],
) -> list[RecommendationResponse]:
    assert current_user.id is not None
    items = await use_case.execute(current_user.id, availability=window)
    return [RecommendationResponse(**asdict(it)) for it in items]


@router.post("/recommendations/task", response_model=list[RecommendationResponse])
async def for_task(
    payload: TaskRequest,
    current_user: CurrentUser,
    use_case: Annotated[GetRecommendations, Depends(get_recommendations_uc)],
    window: Annotated[Availability | None, Depends(availability)],
) -> list[RecommendationResponse]:
    assert current_user.id is not None
    return await task_feed(current_user.id, payload, window, use_case)


@router.post("/recommendations/week")
async def week(
    payload: WeekRequest,
    current_user: CurrentUser,
    use_case: Annotated[PreviewWeek, Depends(get_week_preview)],
) -> WeekResponse:
    assert current_user.id is not None
    user_id = current_user.id
    return await weekly_preview(user_id, payload, use_case)


@router.get("/recommendations/{event_id}/replacement")
async def replacement(
    event_id: int,
    feed_id: Annotated[str, Query(pattern="^[0-9a-f]{24}$")],
    current_user: CurrentUser,
    use_case: Annotated[GetRecommendations, Depends(get_recommendations_uc)],
) -> ReplacementResponse:
    assert current_user.id is not None
    user_id = current_user.id
    result = await use_case.replacement(user_id, event_id, feed_id)
    return ReplacementResponse(**asdict(result))


@router.post("/interactions", response_model=MessageResponse)
async def record_interaction(
    payload: InteractionRequest,
    current_user: CurrentUser,
    use_case: Annotated[RecordInteraction, Depends(get_record_interaction_uc)],
) -> MessageResponse:
    assert current_user.id is not None
    await use_case.execute(
        current_user.id, payload.event_id, payload.action,
        reason=payload.reason, scope=payload.scope
    )
    return MessageResponse(detail="Учтено")


@router.get("/saved", response_model=SavedPageResponse)
async def list_saved(
    current_user: CurrentUser,
    use_case: Annotated[ListSavedEvents, Depends(get_list_saved_uc)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
) -> SavedPageResponse:
    assert current_user.id is not None
    page = await use_case.execute(current_user.id, offset=offset, limit=limit)
    return SavedPageResponse(
        items=[EventDetailResponse.from_entity(e) for e in page.items],
        total=page.total,
        offset=page.offset,
    )


@router.delete("/saved/{event_id}", response_model=MessageResponse)
async def remove_saved(
    event_id: int,
    current_user: CurrentUser,
    use_case: Annotated[RemoveSavedEvent, Depends(get_remove_saved_uc)],
) -> MessageResponse:
    assert current_user.id is not None
    if not await use_case.execute(current_user.id, event_id):
        raise ApiError(HTTP_404_NOT_FOUND, "not_found", "Событие не в сохранённом")
    return MessageResponse(detail="Убрано из сохранённого")
