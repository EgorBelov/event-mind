from datetime import UTC, datetime, timedelta

import pytest
from eval.agent.world import USER_ID, FixedClock, World
from eval.feed.compare import metrics
from pydantic import ValidationError

from eventmind.application.ingestion.normalizer import EventNormalizer
from eventmind.application.ingestion.schemas import ProfiledEvent, Subject
from eventmind.application.ports.llm import StructuredResult
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.meaning import Meaning
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import GetRecommendations
from eventmind.config import Settings
from eventmind.domain.events.availability import Availability
from eventmind.domain.events.entities import Event
from eventmind.domain.recommender.weights import ScoringWeights


def test_flash_only_and_precision():
    with pytest.raises(ValidationError):
        Settings(deepseek_model="unsupported")
    assert metrics([0], [3] * 5)["precision"] == 0.2
    assert metrics([], [0])["recall"] is None


async def test_grounded_subjects_do_not_override_publication():
    class Fake:
        async def structured_output_result(self, messages, schema, **kwargs):
            return StructuredResult(
                ProfiledEvent(
                    subjects=[
                        Subject(subject="задача", quote=q, direction="область")
                        for q in ["текст", "несуществующая цитата", " "]
                    ]
                ),
                "fake",
            )

    normalizer = EventNormalizer(Fake(), semantic=True)
    a = await normalizer.normalize(title="Встреча", raw_description="текст", source_url=None)
    assert not a.is_event and [s.quote for s in a.subjects] == ["текст"]


async def test_semantic_feed_constraints_cache_and_legacy():
    now = datetime(2030, 1, 1, tzinfo=UTC)
    hour = timedelta(hours=1)
    events = []
    for i in range(1, 8):
        v = [0.0, 1.0] if i == 1 else [1.0, 0.0]
        meaning = Meaning(
            encoder="test",
            original="описание",
            subjects=[],
            context=[],
            technologies=[],
            nearest=[],
            raw_vector=v,
            subject_vectors=[],
            branch_vectors=[],
        )
        events.append(
            Event(
                id=i,
                title=str(i),
                source="test",
                format="online",
                city="any",
                level="any",
                date="",
                description="",
                embedding=v,
                meaning=meaning.model_dump(),
                start_at=now + hour,
                end_at=now + 2 * hour,
            )
        )
    world = World(events, now=now)
    world.user.embedding = [1.0, 0.0]
    world.user.profile.anti_interests = ["blocked"]
    world.user.interactions = [(2, "hide")]
    world.events[3].topics = ["blocked"]
    world.events[4].tech_stack = ["Blocked"]
    world.events[5].end_at = now + 3 * hour
    world.events[6].meaning = None

    def feed(flag):
        return GetRecommendations(
            world.uow,
            world,
            HybridRanker(),
            world.cache,
            FixedClock(now),
            RecommenderConfig(semantic_profile=flag, encoder_version="test"),
            ScoringWeights(),
        )

    assert {x.event_id for x in await feed(False).execute(USER_ID)} == {1, 5, 6, 7}
    assert {x.event_id for x in await feed(True).execute(USER_ID)} == {5, 6, 7}
    span = Availability(now, now + 2 * hour)
    assert {x.event_id for x in await feed(True).execute(USER_ID, availability=span)} == {6, 7}
    assert {x.event_id for x in await feed(False).execute(USER_ID)} == {1, 5, 6, 7}


def test_blind_grades_replay():
    from eval.feed.verify import verify

    verify()
