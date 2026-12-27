from datetime import UTC, datetime, timedelta

from eval.agent.world import USER_ID, FixedClock, World

from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import GetRecommendations
from eventmind.domain.events.entities import Event
from eventmind.domain.recommender.weights import ScoringWeights


async def test_cached_day_expires_at_local_midnight() -> None:
    start = datetime(2027, 6, 15, 21, tzinfo=UTC)
    event = Event(
        id=1, title="Go", city="moscow", source="fixture", description="",
        format="online", level="any", date="2027-06-16", date_only=True,
        start_at=start, utc_offset_minutes=180,
    )
    now = start + timedelta(days=1, seconds=-1)
    world = World([event], now=now)

    async def read(current: datetime):
        return await GetRecommendations(
            world.uow, world, HybridRanker(), world.cache, FixedClock(current),
            RecommenderConfig(), ScoringWeights(),
        ).execute(USER_ID)

    items = await read(now)
    assert items[0].start_at is None and items[0].time_precision == "day"
    assert await read(now + timedelta(seconds=1)) == []
