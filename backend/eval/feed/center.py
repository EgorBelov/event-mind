"""A single offline ablation. Reuse the production feed with centered profile vectors."""

from datetime import UTC, datetime
from statistics import mean

from eval.agent.world import USER_ID, FixedClock, World
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.meaning import Meaning
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import GetRecommendations
from eventmind.domain.events.entities import Event
from eventmind.domain.recommender.user_model import UserProfile
from eventmind.domain.recommender.weights import ScoringWeights


async def centered(events: list[Event], profile: UserProfile, user: list[float]) -> list[int]:
    from dataclasses import replace

    ps = [Meaning.model_validate(e.meaning) for e in events]
    center = [mean(col) for col in zip(*(p.raw_vector for p in ps), strict=True)]

    def shift(v: list[float]) -> list[float]:
        return [x - y for x, y in zip(v, center, strict=True)]

    for p in ps:
        p.raw_vector = shift(p.raw_vector)
        p.subject_vectors = list(map(shift, p.subject_vectors))
        p.branch_vectors = list(map(shift, p.branch_vectors))
    pool = [replace(e, meaning=p.model_dump()) for e, p in zip(events, ps, strict=True)]
    now = datetime(2030, 1, 1, tzinfo=UTC)
    w = World(pool, now=now)
    w.user.profile = profile
    w.user.embedding = shift(user)
    feed = GetRecommendations(
        w.uow,
        w,
        HybridRanker(),
        w.cache,
        FixedClock(now),
        RecommenderConfig(result_limit=5, semantic_profile=True, encoder_version=ps[0].encoder),
        ScoringWeights(),
    )
    return [item.event_id - 1 for item in await feed.execute(USER_ID)]
