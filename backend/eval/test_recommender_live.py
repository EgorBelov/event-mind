"""Явная проверка от извлечения интересов до ленты. Расходует квоту LLM."""

from datetime import UTC, datetime, timedelta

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
from eventmind.infrastructure.llm.chain import LLMChain
from eventmind.infrastructure.llm.providers import create_llm_chain

# HTTP-клиент провайдера переиспользует соединения между вызовами.
pytestmark = pytest.mark.asyncio(loop_scope="module")

NOW = datetime(2026, 7, 10, tzinfo=UTC)
STRATEGIES: tuple[RankingStrategy, ...] = ("hybrid", "rules", "focused")


def _live_chain() -> LLMChain:
    settings = Settings()
    key = (
        settings.gigachat_api_key
        if settings.llm_provider == "gigachat"
        else settings.deepseek_api_key
    )
    if not key.get_secret_value().strip():
        pytest.skip(f"Нужен ключ для {settings.llm_provider}")
    return create_llm_chain(settings)


@pytest.mark.parametrize(("wanted", "excluded"), [("backend", "frontend"), ("frontend", "backend")])
async def test_profile_changes_top_event(wanted: str, excluded: str) -> None:
    profile = await ProfileExtractor(_live_chain()).extract(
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


async def test_learning_goal_survives_profile_extraction() -> None:
    from eventmind.application.recommender.goals import GoalPlanner
    from eventmind.domain.events.taxonomy import slugify_code
    from eventmind.domain.recommender.user_model import UserProfile

    chain = _live_chain()
    topics = ["python", "kubernetes", "frontend"]
    extracted = await ProfileExtractor(chain).extract(
        "Работаю с Python. Интересуют встречи по Kubernetes. "
        "Моя цель — освоить Kubernetes с нуля, опыта с ним нет. "
        "Мероприятия по frontend не интересуют.",
        known_topics=topics,
    )
    stack = {slugify_code(t) for t in extracted.stack}
    assert "python" in stack and "kubernetes" not in stack
    assert "kubernetes" in extracted.interests and extracted.goals
    profile = UserProfile(
        user_id=USER_ID,
        stack=extracted.stack,
        interests=extracted.interests,
        goals=extracted.goals,
        anti_interests=extracted.anti_interests,
    )
    gaps = await GoalPlanner(chain).plan(profile, known_topics=topics)
    assert gaps and "kubernetes" in gaps
    assert not {"python", "frontend"}.intersection(gaps)
    user = build_user_context(UserPrefs(skill_gaps=gaps), {})
    events = [EventFeatures(id=1, topics=["python"]), EventFeatures(id=2, topics=["kubernetes"])]
    ranked = HybridRanker(strategy="focused").rank(user, events, {}, now=NOW)
    assert ranked[0].event_id == 2 and ranked[0].breakdown["skill_gap"] > 0


@pytest.mark.parametrize(
    ("announcement", "start", "end"),
    [
        ("16 июня 2027 года в Москве", None, None),
        ("16 июня 2027 года с 19:00 до 21:00 МСК в Москве", 16, 18),
        ("16 июня 2027 года в 00:00 МСК в Москве", 21, None),
    ],
)
async def test_event_time(announcement: str, start: int | None, end: int | None) -> None:
    from eventmind.application.ingestion.normalizer import EventNormalizer
    from eventmind.domain.events.availability import Availability

    event = await EventNormalizer(_live_chain()).normalize(
        title="Митап Python Backend",
        raw_description=f"{announcement}. Практикум для разработчиков по FastAPI и PostgreSQL.",
        source_url=None,
    )
    assert event.is_event and event.date == "2027-06-16"
    assert event.date_only == (start is None)
    assert event.start_at and event.start_at.tzinfo
    if start is not None:
        assert event.start_at.astimezone(UTC) == datetime(
            2027, 6, 15 if start == 21 else 16, start, tzinfo=UTC
        )
    if end is None:
        assert event.end_at is None
    else:
        assert event.end_at == datetime(2027, 6, 16, end, tzinfo=UTC)
    window = Availability(
        datetime(2027, 6, 16, 15, tzinfo=UTC), datetime(2027, 6, 16, 18, tzinfo=UTC)
    )
    assert window.fits(
        event.start_at, event.end_at, date_only=event.date_only, now=NOW
    ) == (end is not None)


async def test_live_summary_keeps_original_recommendation() -> None:
    from eventmind.application.recommender.explain import ExplainEvent

    chain = _live_chain()
    world = World(
        [
            Event(
                id=1,
                title="Встреча разработчиков Python",
                source="fixture",
                description="Практикум для начинающих. Разберём тестирование API с pytest.",
                topics=["python"],
                date="",
                city="any",
                level="junior",
                format="online",
            )
        ],
        now=NOW,
    )
    world.user.profile.interests = ["python"]
    clock, weights = FixedClock(NOW), ScoringWeights()
    feed = GetRecommendations(
        world.uow, world, HybridRanker(), world.cache, clock, RecommenderConfig(), weights
    )
    (item,) = await feed.execute(USER_ID)
    world.user.profile.interests = ["frontend"]
    explain = ExplainEvent(world, world.uow, chain, world.cache, clock, weights)
    result = await explain.execute(1, user_id=USER_ID, feed_id=item.feed_id)
    assert result and result.summary_source == "llm" and result.summary.strip()
    from eventmind.domain.events.labels import public_text

    assert public_text(result.summary) and any("а" <= c <= "я" for c in result.summary.lower())
    assert result.reason_source == "feed" and result.reasons == item.reasons
    assert "python" in result.reasons[0].lower()
    assert sum(c.value for c in result.contributions) == pytest.approx(item.score, abs=0.0005)


async def test_hide_for_time_keeps_topic() -> None:
    from eval.agent.world import QueryEmbedding, build_stack

    async def encode(_: str) -> list[float]:
        return [1.0, 0.0]

    chain = _live_chain()
    world = World(
        [
            Event(
                id=i,
                title=f"Практикум Python {i}",
                start_at=NOW + timedelta(days=i),
                end_at=NOW + timedelta(days=i, hours=2),
                source="fixture",
                topics=["python"],
                description="Встреча для разработчиков",
                date="",
                city="any",
                level="junior",
                format="online",
            )
            for i in (1, 2)
        ],
        now=NOW,
    )
    world.user.profile.interests = ["python"]
    stack = build_stack(world, agent_llm=chain, gateway=chain, embedding=QueryEmbedding(encode, 2))
    feed = await stack.recommendations.execute(USER_ID)
    shown = await stack.agent.execute(USER_ID, "Подбери мне встречи по моим интересам.")
    assert shown.events and not shown.degraded
    target = shown.events[0].id
    assert target is not None
    reply = await stack.agent.execute(
        USER_ID, "Скрой только первую встречу. Время неудобное, Python мне по-прежнему интересен."
    )
    calls = [c for c in reply.tool_calls if c.tool == "record_feedback" and c.status == "ok"]
    assert calls and calls[0].arguments.get("reason") == "time"
    assert world.user.interactions == [(target, "hide")]
    assert not world.user.stats and world.user.profile.interests == ["python"]
    swap = await stack.recommendations.replacement(USER_ID, target, feed[0].feed_id)
    assert swap.item and swap.item.event_id != target
    assert swap.item.reasons[0] == "Тема та же, а время другое."
    assert not world.user.stats and world.user.profile.interests == ["python"]
    remaining = await stack.recommendations.execute(USER_ID)
    assert len(remaining) == 1 and remaining[0].event_id != target


async def test_week_depends_on_description_and_goal() -> None:
    """Одинаковое время и исходное название. Отличаются программа и цель пользователя."""
    from eventmind.application.ingestion.normalizer import EventNormalizer
    from eventmind.application.recommender.goals import GoalPlanner
    from eventmind.application.recommender.week import PreviewWeek
    from eventmind.domain.events.availability import Availability, WeekAvailability
    from eventmind.domain.events.labels import skill_code
    from eventmind.domain.recommender.user_model import UserProfile

    chain = _live_chain()
    programs = {
        "kubernetes": "Научимся разворачивать контейнеры в Kubernetes и обновлять приложения.",
        "postgresql": "Научимся создавать таблицы и строить индексы в PostgreSQL.",
    }
    events = []
    for i, (key, program) in enumerate(programs.items(), 1):
        normalized = await EventNormalizer(chain).normalize(
            title="Открытое занятие для начинающих",
            raw_description=(
                "16 июня 2027 года с 19:00 до 21:00 МСК. Онлайн-практикум. " + program
            ),
            source_url=None,
        )
        assert normalized.is_event and normalized.start_at and normalized.end_at
        assert key in {skill_code(t) for t in normalized.tech_stack}
        events.append(Event(
            id=i, source="fixture", title=normalized.title, description=normalized.description,
            format=normalized.format, level=normalized.level, city=normalized.city,
            date=normalized.date, start_at=normalized.start_at, end_at=normalized.end_at,
            date_only=normalized.date_only, topics=normalized.topics,
            tech_stack=normalized.tech_stack, quality_score=normalized.quality_score,
        ))
    world = World(events, now=NOW)
    preview = PreviewWeek(
        world.uow, world, HybridRanker(), FixedClock(NOW), RecommenderConfig(), ScoringWeights()
    )
    window = WeekAvailability((Availability(
        datetime(2027, 6, 16, 15, tzinfo=UTC), datetime(2027, 6, 16, 18, tzinfo=UTC)
    ),))
    for expected, skill in enumerate(("Kubernetes", "PostgreSQL"), 1):
        extracted = await ProfileExtractor(chain).extract(
            f"Пишу на Python. Моя единственная цель на неделю — изучить {skill} с нуля.",
            known_topics=list(programs),
        )
        assert extracted.goals
        profile = UserProfile(user_id=USER_ID, stack=extracted.stack, goals=extracted.goals)
        gaps = await GoalPlanner(chain).plan(profile, known_topics=list(programs))
        assert gaps and skill.lower() in gaps
        profile.skill_gaps = gaps
        world.user.profile = profile
        result = await preview.execute(
            USER_ID, window, skills=[], budget_minutes=120, break_minutes=0
        )
        assert [step.event.id for step in result.steps] == [expected]
        assert skill in result.steps[0].reason
        assert not world.user.stats and not world.user.interactions

    # Контроль: нет извлечённых тем и технологий, время само по себе не даёт совпадения.
    for event in events:
        event.topics = []
        event.tech_stack = []
    without_content = await preview.execute(
        USER_ID, window, skills=[], budget_minutes=120, break_minutes=0
    )
    assert without_content.steps == []
