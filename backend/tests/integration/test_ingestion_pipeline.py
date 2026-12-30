"""Integration: пайплайн ingestion (load идемпотентно → normalize) на живой БД.

Источник и LLM-нормализатор фейковые (детерминизм), БД реальная (pgvector).
"""
from __future__ import annotations

from collections.abc import Sequence

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from eventmind.application.ingestion.config import IngestionConfig
from eventmind.application.ingestion.normalizer import NormalizedResult
from eventmind.application.ingestion.use_cases import LoadSource, NormalizeRawEvents
from eventmind.application.ports.sources import RawEventDraft
from eventmind.infrastructure.db.events_uow import SqlAlchemyEventsUnitOfWork
from eventmind.infrastructure.db.models import EventModel, EventTopicModel, RawEventModel

pytestmark = pytest.mark.usefixtures("clean_tables")

CONFIG = IngestionConfig(normalize_batch_size=50, max_normalize_retries=3)


class FakeSource:
    name = "fake"

    def __init__(self, drafts: list[RawEventDraft]) -> None:
        self._drafts = drafts

    async def fetch(self, limit: int = 20) -> list[RawEventDraft]:
        return self._drafts[:limit]


class FakeQueue:
    def __init__(self) -> None:
        self.enqueued: list[str] = []

    async def enqueue(self, task: str, **kw: object) -> None:
        self.enqueued.append(task)


class FakeNormalizer:
    """news→не событие; boom→исключение; иначе IT-событие с topics=[backend]."""

    async def normalize(
        self, *, title: str, raw_description: str, source_url: str | None
    ) -> NormalizedResult:
        if "boom" in title.lower():
            raise RuntimeError("llm down")
        if "news" in title.lower():
            return NormalizedResult(
                is_event=False, title=title, description="", format="unknown",
                city="unknown", level="unknown", date="", topics=[],
                event_type="unknown", target_audience="", tech_stack=[],
                seniority="any", quality_score=None, hype_score=None,
            )
        return NormalizedResult(
            is_event=True, title=title, description=raw_description, format="offline",
            city="moscow", level="middle", date="", topics=["backend"],
            event_type="meetup", target_audience="", tech_stack=["Python"],
            seniority="middle", quality_score=8, hype_score=7,
        )


class FakeEmbedding:
    dimension = 384
    model_version = "fake"

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.1] * 384 for _ in texts]

    async def embed_text(self, text: str) -> list[float]:
        return [0.1] * 384


def _factory(session_factory: async_sessionmaker):
    return lambda: SqlAlchemyEventsUnitOfWork(session_factory)


async def _count(session_factory: async_sessionmaker, model: type) -> int:
    async with session_factory() as s:
        return int((await s.execute(select(func.count()).select_from(model))).scalar_one())


async def test_load_is_idempotent_and_normalize_creates_events(
    session_factory: async_sessionmaker,
) -> None:
    drafts = [
        RawEventDraft(title="Python MeetUp #14", raw_description="doc", source_url="http://e/1"),
        RawEventDraft(title="Company News", raw_description="pr", source_url="http://e/2"),
        RawEventDraft(title="dup", raw_description="x", source_url="http://e/1"),  # дубль url
    ]
    queue = FakeQueue()
    load = LoadSource(_factory(session_factory), queue)

    r1 = await load.execute(FakeSource(drafts), limit=20)
    assert r1.fetched == 3 and r1.added == 2 and r1.duplicates == 1
    assert queue.enqueued == ["normalize_raw_events"]

    # повторная загрузка — ничего нового (идемпотентность по source+url)
    r2 = await load.execute(FakeSource(drafts), limit=20)
    assert r2.added == 0

    normalize = NormalizeRawEvents(
        _factory(session_factory), FakeNormalizer(), FakeEmbedding(), CONFIG  # type: ignore[arg-type]
    )
    result = await normalize.execute()
    assert result.processed == 2  # два уникальных raw
    assert result.events_created == 1  # meetup
    assert result.non_it == 1          # news

    assert await _count(session_factory, EventModel) == 1
    assert await _count(session_factory, EventTopicModel) == 1  # topic слинкован

    async with session_factory() as s:
        event = (await s.execute(select(EventModel))).scalars().one()
    assert event.city == "moscow"
    # снят #14 (номер выпуска); город добавляется суффиксом (анти-флуд по городам)
    assert event.series_slug == "python-meetup--moscow"
    assert event.embedding is not None
    assert event.tech_stack == ["Python"]


async def test_failed_normalization_goes_to_dlq_with_retry_count(
    session_factory: async_sessionmaker,
) -> None:
    drafts = [RawEventDraft(title="boom event", raw_description="x", source_url="http://e/9")]
    await LoadSource(_factory(session_factory), FakeQueue()).execute(FakeSource(drafts))

    normalize = NormalizeRawEvents(
        _factory(session_factory), FakeNormalizer(), FakeEmbedding(), CONFIG  # type: ignore[arg-type]
    )
    r1 = await normalize.execute()
    assert r1.failed == 1

    # статус failed, retry_count вырос

    async with session_factory() as s:
        raw = (await s.execute(select(RawEventModel))).scalars().one()
    assert raw.status == "failed"
    assert raw.retry_count == 1

    # повторные прогоны увеличивают retry_count, пока не исчерпан лимит → больше не берём
    await normalize.execute()  # retry 2
    await normalize.execute()  # retry 3 == max → в следующий раз не выбирается
    r_after = await normalize.execute()
    assert r_after.processed == 0  # исчерпал ретраи, из очереди обработки выпал


async def test_same_event_from_another_source_becomes_duplicate(
    session_factory: async_sessionmaker,
) -> None:
    """P1 №8: тот же митап с другого сайта (другой URL, тот же смысл и город) —
    не второе событие, а raw со статусом duplicate и ссылкой на первое."""
    first = [RawEventDraft(title="Go Meetup #5", raw_description="Go", source_url="http://a/1")]
    second = [RawEventDraft(title="Go-митап #5", raw_description="Go", source_url="http://b/1")]
    load = LoadSource(_factory(session_factory), FakeQueue())
    normalize = NormalizeRawEvents(
        _factory(session_factory), FakeNormalizer(), FakeEmbedding(), CONFIG  # type: ignore[arg-type]
    )
    await load.execute(FakeSource(first))
    assert (await normalize.execute()).events_created == 1
    await load.execute(FakeSource(second))
    result = await normalize.execute()
    assert result.duplicates == 1 and result.events_created == 0

    async with session_factory() as s:
        event_id = (await s.execute(select(EventModel.id))).scalar_one()
        query = select(RawEventModel).where(RawEventModel.source_url == "http://b/1")
        dup = (await s.execute(query)).scalar_one()
    assert dup.status == "duplicate" and dup.duplicate_of == event_id


async def test_incomplete_preserves_analysis_without_publication(
    session_factory: async_sessionmaker,
) -> None:
    class Incomplete(FakeNormalizer):
        async def normalize(self, **kw: str) -> NormalizedResult:
            from eventmind.application.ingestion.normalizer import postprocess
            from eventmind.application.ingestion.schemas import NormalizedEvent

            return postprocess(NormalizedEvent(
                title=kw["title"], description="doc", topics=["testing", "qa"],
                format="unknown", city="unknown", date="", level="unknown", event_type="unknown",
            ))

    factory = _factory(session_factory)
    await LoadSource(factory, FakeQueue()).execute(FakeSource([
        RawEventDraft(title="Talk", raw_description="doc", source_url="https://example.org/a")
    ]))
    case = NormalizeRawEvents(
        factory, Incomplete(), FakeEmbedding(), CONFIG  # type: ignore[arg-type]
    )
    result = await case.execute()
    assert result.incomplete == 1 and result.non_it == 0 and result.made_progress
    assert (await case.execute()).processed == 0
    assert await _count(session_factory, EventModel) == 0
    assert await _count(session_factory, EventTopicModel) == 0
    async with session_factory() as session:
        raw = (await session.execute(select(RawEventModel))).scalars().one()
        assert raw.status == "incomplete" and raw.semantic_topics == ["qa"]


async def test_profile_roundtrip(session_factory: async_sessionmaker) -> None:
    from datetime import UTC, datetime

    from eventmind.application.ingestion.normalizer import EventNormalizer
    from eventmind.application.ingestion.schemas import ProfiledEvent, Subject
    from eventmind.application.ports.llm import StructuredResult
    from eventmind.application.recommender.meaning import relevance
    from eventmind.infrastructure.recommender.candidate_generator import PgvectorCandidateGenerator

    class Gateway:
        calls = 0

        async def structured_output_result(self, messages, schema, **kwargs):
            self.calls += 1
            assert schema is ProfiledEvent
            return StructuredResult(ProfiledEvent(
                topics=["build"], event_type="meetup", format="online", date="2033-01-10",
                subjects=[Subject(subject="проверка", quote="проверка", direction="методы")],
                tech_stack=["Demo"],
            ), "fixture")

    gateway = Gateway()
    await LoadSource(_factory(session_factory), FakeQueue()).execute(FakeSource([
        RawEventDraft(title="Семинар", raw_description="проверка 2033-01-10", source_url="http://e/h")
    ]))
    normalizer = EventNormalizer(gateway, semantic=True)  # type: ignore[arg-type]
    result = await NormalizeRawEvents(
        _factory(session_factory), normalizer, FakeEmbedding(), CONFIG
    ).execute()
    assert result.events_created == 1
    candidates = PgvectorCandidateGenerator(session_factory)
    for excluded in [(), ("demo",), ("build",)]:
        rows = await candidates.generate(user_embedding=[0.1]*384, city=None, limit=10,
            now=datetime(2032,1,1,tzinfo=UTC),excluded_topics=excluded)
        if excluded:
            assert not rows
        else:
            assert relevance([0.1]*384, rows[0], "fake") == pytest.approx(1)
            assert relevance([0.1]*384, rows[0], "other") is None
    assert gateway.calls == 1
