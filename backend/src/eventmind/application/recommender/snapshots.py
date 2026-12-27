"""Краткоживущий разбор уже показанных карточек. Не содержит текст профиля или векторы."""
import json
from dataclasses import asdict, dataclass

from eventmind.application.ports.cache import Cache


@dataclass(slots=True)
class Decision:
    reasons: list[str]
    breakdown: dict[str, float]
    order_reasons: list[str]


def _key(user_id: int, feed_id: str) -> str:
    return f"reco:decisions:v1:{user_id}:{feed_id}"


async def save_decisions(
    cache: Cache, user_id: int, feed_id: str, decisions: dict[int, Decision], *, ttl: int
) -> None:
    if decisions:
        await cache.set(
            _key(user_id, feed_id),
            json.dumps({k: asdict(v) for k, v in decisions.items()}, ensure_ascii=False),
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
