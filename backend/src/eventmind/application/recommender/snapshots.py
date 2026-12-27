"""Краткоживущий разбор уже показанных карточек. Не содержит текст профиля или векторы."""
import json
from dataclasses import asdict, dataclass
from datetime import datetime

from eventmind.application.ports.cache import Cache
from eventmind.domain.events.availability import Availability


@dataclass(slots=True)
class Decision:
    reasons: list[str]
    breakdown: dict[str, float]
    order_reasons: list[str]


def _key(user_id: int, feed_id: str) -> str:
    return f"reco:decisions:v1:{user_id}:{feed_id}"


@dataclass(slots=True)
class FeedSnapshot:
    shown: set[int]
    window: Availability | None
    similarities: dict[int, float] | None
    new_topic: bool


async def save_decisions(
    cache: Cache, user_id: int, feed_id: str, decisions: dict[int, Decision], *,
    ttl: int, availability: Availability | None = None,
    similarities: dict[int, float] | None = None, new_topic: bool = False,
) -> None:
    if decisions:
        rows = {str(k): asdict(v) for k, v in decisions.items()}
        # У старых подборок нет информации об ограничениях. Для них доступно только объяснение.
        payload = {
            **rows,
            **({"similarities": similarities, "new_topic": new_topic}
               if similarities is not None else {}),
            "window": [availability.start.isoformat(), availability.end.isoformat()]
            if availability else None,
        }
        await cache.set(
            _key(user_id, feed_id),
            json.dumps(payload, ensure_ascii=False),
            ttl_seconds=ttl,
        )


async def read_decision(
    cache: Cache, user_id: int, feed_id: str, event_id: int
) -> Decision | None:
    value = await cache.get(_key(user_id, feed_id))
    if value is None:
        return None
    row = json.loads(value).get(str(event_id))
    return Decision(**row) if row else None


async def read_feed(
    cache: Cache, user_id: int, feed_id: str, event_id: int
) -> FeedSnapshot | None:
    data = json.loads(await cache.get(_key(user_id, feed_id)) or "{}")
    if str(event_id) not in data or "window" not in data:
        return None
    window = data.pop("window")
    span = None
    if window:
        span = Availability(datetime.fromisoformat(window[0]), datetime.fromisoformat(window[1]))
    values = data.pop("similarities", None)
    scores = {int(key): v for key, v in values.items()} if values is not None else None
    new_topic = data.pop("new_topic", False)
    return FeedSnapshot({int(key) for key in data}, span, scores, new_topic)
