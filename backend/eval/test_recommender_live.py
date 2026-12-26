"""Явная проверка от извлечения интересов до ленты. Расходует квоту LLM."""

from datetime import UTC, datetime

import pytest

from eval.agent.world import USER_ID, FixedClock, World
from eventmind.application.ports.recommender import UserPrefs
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.profile_extractor import ProfileExtractor
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import GetRecommendations, build_user_context
from eventmind.config import Settings
from eventmind.domain.events.entities import Event
from eventmind.domain.recommender.scoring import EventFeatures, RankingStrategy
from eventmind.domain.recommender.weights import ScoringWeights
from eventmind.infrastructure.llm.providers import create_llm_chain

# HTTP-клиент провайдера переиспользует соединения между вызовами.
pytestmark = pytest.mark.asyncio(loop_scope="module")

NOW = datetime(2026, 7, 10, tzinfo=UTC)
STRATEGIES: tuple[RankingStrategy, ...] = ("hybrid", "rules", "focused")


@pytest.mark.parametrize(("wanted", "excluded"), [("backend", "frontend"), ("frontend", "backend")])
async def test_profile_changes_top_event(wanted: str, excluded: str) -> None:
    settings = Settings()
    key = (
        settings.gigachat_api_key
        if settings.llm_provider == "gigachat"
        else settings.deepseek_api_key
    )
    if not key.get_secret_value().strip():
        pytest.skip(f"Нужен ключ для {settings.llm_provider}")

    profile = await ProfileExtractor(create_llm_chain(settings)).extract(
        f"Мне интересны встречи по {wanted}. Не хочу видеть мероприятия по {excluded}.",
        known_topics=["backend", "frontend"],
    )
    assert wanted in profile.interests and excluded in profile.anti_interests
    prefs = UserPrefs(interests=profile.interests, anti_interests=profile.anti_interests)
    user = build_user_context(prefs, {})
    events = [
        EventFeatures(id=1, topics=["frontend"]),
        EventFeatures(id=2, topics=["backend"]),
    ]
    for strategy in STRATEGIES:
        ranked = HybridRanker(strategy=strategy).rank(user, events, {}, now=NOW)
        assert ranked[0].event_id == (2 if wanted == "backend" else 1), strategy
        assert ranked[0].score > ranked[1].score, strategy

    # Устаревший вектор ведёт к исключённой теме. У нужной встречи вектора ещё нет.
    world = World(
        [
            Event(
                id=i,
                source="fixture",
                title=topic,
                description="",
                city="any",
                format="online",
                level="any",
                date="",
                topics=[topic],
                embedding=[1.0, 0.0] if topic == excluded else None,
            )
            for i, topic in enumerate(("frontend", "backend"), start=1)
        ],
        now=NOW,
    )
    world.user.embedding = [1.0, 0.0]
    world.user.profile.interests = profile.interests
    world.user.profile.anti_interests = profile.anti_interests
    feed = GetRecommendations(
        world.uow,
        world,
        HybridRanker(strategy="focused"),
        world.cache,
        FixedClock(NOW),
        RecommenderConfig(candidate_limit=1),
        ScoringWeights(),
    )
    items = await feed.execute(USER_ID)
    assert [item.title for item in items] == [wanted]
