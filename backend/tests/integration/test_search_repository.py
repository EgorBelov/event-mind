"""Integration: три ретривера гибридного поиска на настоящем Postgres (P1 №7).

Проверяем то, что не проверить фейками: русскую морфологию `to_tsvector`
(«митапы» находит «митап»), OR-запрос с ранжированием, порог cosine у kNN и
общие жёсткие фильтры.
"""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from eventmind.application.ports.search import SearchQuery
from eventmind.config import Settings
from eventmind.infrastructure.db.models import EventModel
from eventmind.infrastructure.db.search import SqlAlchemySearchRepository

pytestmark = pytest.mark.usefixtures("clean_tables")

NOW = datetime.now(UTC)
GO = [1.0] + [0.0] * 383
FRONT = [0.0, 1.0] + [0.0] * 382


def _seed(db_url: str) -> dict[str, int]:
    async def run() -> dict[str, int]:
        engine = create_async_engine(db_url)
        sf = async_sessionmaker(engine, expire_on_commit=False)
        ids: dict[str, int] = {}
        async with sf() as s:
            for key, title, desc, city, vec in (
                ("kafka", "Митап по Kafka", "Стриминг и очереди сообщений", "moscow", GO),
                ("go", "Go-конференция", "Конкурентность в Go, highload", "moscow", GO),
                ("react", "React Day", "Фронтенд и хуки", "spb", FRONT),
            ):
                ev = EventModel(
                    source="seed", title=title, description=desc, format="offline", city=city,
                    level="any", date="", start_at=NOW + timedelta(days=3), tech_stack=[],
                    embedding=vec,
                )
                s.add(ev)
                await s.flush()
                ids[key] = ev.id
            await s.commit()
        await engine.dispose()
        return ids

    return asyncio.run(run())


def test_text_search_uses_russian_morphology_and_or_terms(settings: Settings) -> None:
    ids = _seed(settings.database_url)
    engine = create_async_engine(settings.database_url)
    repo = SqlAlchemySearchRepository(async_sessionmaker(engine, expire_on_commit=False))

    async def run() -> None:
        found = await repo.text_search(SearchQuery(), "митапы про kafka", limit=5, now=NOW)
        assert [e.id for e in found] == [ids["kafka"]]
        # OR лексем: «конференции» или «хуки» — оба события, город фильтрует жёстко
        both = await repo.text_search(SearchQuery(), "конференции хуки", limit=5, now=NOW)
        assert {e.id for e in both} == {ids["go"], ids["react"]}
        moscow = await repo.text_search(
            SearchQuery(city="moscow"), "конференции хуки", limit=5, now=NOW
        )
        assert [e.id for e in moscow] == [ids["go"]]
        assert await repo.text_search(SearchQuery(), "!!!", limit=5, now=NOW) == []
        await engine.dispose()

    asyncio.run(run())


def test_semantic_search_respects_threshold_and_filters(settings: Settings) -> None:
    ids = _seed(settings.database_url)
    engine = create_async_engine(settings.database_url)
    repo = SqlAlchemySearchRepository(async_sessionmaker(engine, expire_on_commit=False))

    async def run() -> None:
        near = await repo.semantic_search(
            SearchQuery(), GO, limit=5, now=NOW, min_similarity=0.5
        )
        assert {e.id for e in near} == {ids["kafka"], ids["go"]}  # React ортогонален
        spb = await repo.semantic_search(
            SearchQuery(city="spb"), FRONT, limit=5, now=NOW, min_similarity=0.5
        )
        assert [e.id for e in spb] == [ids["react"]]
        await engine.dispose()

    asyncio.run(run())


async def test_local_day_and_interval_shared_by_search_and_feed(settings: Settings) -> None:
    from eventmind.application.ingestion.normalizer import postprocess
    from eventmind.application.ingestion.schemas import NormalizedEvent
    from eventmind.domain.events.entities import Event
    from eventmind.infrastructure.db.event_repositories import SqlAlchemyEventRepository
    from eventmind.infrastructure.recommender.candidate_generator import PgvectorCandidateGenerator

    engine = create_async_engine(settings.database_url)
    sf = async_sessionmaker(engine, expire_on_commit=False)
    async with sf.begin() as session:
        for title, start, end in [
            ("day", "2027-06-16", ""),
            ("night", "2027-06-16T00:00+10:00", ""),
            ("evening", "2027-06-16T19:00+10:00", "2027-06-16T20:00+10:00"),
            ("long", "2027-06-16T01:00+10:00", "2027-06-17T03:00+10:00"),
            ("unknown", "", ""),
        ]:
            item = postprocess(NormalizedEvent(date=start, end_at=end, city="vladivostok"))
            await SqlAlchemyEventRepository(session).add(Event(
                title=title, city=item.city, format="offline", level="any", source="fixture",
                description="", date=item.date, start_at=item.start_at, end_at=item.end_at,
                date_only=item.date_only, utc_offset_minutes=item.utc_offset_minutes,
            ), [])
    repo = SqlAlchemySearchRepository(sf)
    generator = PgvectorCandidateGenerator(sf)
    for hour, expected in [
        (2, {"day", "evening", "long", "unknown"}),  # полдень во Владивостоке
        (9, {"day", "evening", "long", "unknown"}),
        (10, {"day", "long", "unknown"}),
        (14, {"long", "unknown"}),
        (17, {"unknown"}),
    ]:
        now = datetime(2027, 6, 16, hour, tzinfo=UTC)
        feed = await generator.generate(user_embedding=None, city=None, limit=20, now=now)
        found = await repo.search(SearchQuery(), limit=20, now=now)
        assert {e.title for e in feed} == {e.title for e in found} == expected
        if hour == 2:
            day = next(e for e in feed if e.title == "day")
            assert day.utc_offset_minutes == 600 and day.public_start is None
    dated = await repo.search(
        SearchQuery(date_from="2027-06-16", date_to="2027-06-16"), limit=20, now=NOW
    )
    assert {e.title for e in dated} == {"day", "night", "long", "evening"}
    await engine.dispose()


def test_literal_search_does_not_expand_sql_wildcards(settings: Settings) -> None:
    ids = _seed(settings.database_url)

    async def run() -> None:
        engine = create_async_engine(settings.database_url)
        try:
            async with engine.begin() as conn:
                await conn.execute(
                    EventModel.__table__.update().where(EventModel.id == ids["go"])
                    .values(description="Покрытие 90% и имя_поля")
                )
            repo = SqlAlchemySearchRepository(async_sessionmaker(engine, expire_on_commit=False))
            for term in ("%", "_", "ИМЯ_ПОЛЯ"):
                rows = await repo.search(SearchQuery(free_text=term), limit=5, now=NOW)
                assert [e.id for e in rows] == [ids["go"]]
        finally:
            await engine.dispose()

    asyncio.run(run())


def test_flash_date_only_search_through_api(settings: Settings) -> None:
    import json
    from unittest.mock import AsyncMock, Mock

    from eval.feed.request_labels import ANSWERS
    from fastapi.testclient import TestClient

    from eventmind.application.search.schemas import SearchFilters
    from eventmind.interfaces.api.app import create_app

    day = datetime(2030, 1, 2, tzinfo=UTC)
    saved = next(x for x in json.loads(ANSWERS.read_text())
                 if x["phrase"] == "Вебинары онлайн 2 января 2030 года")

    async def seed() -> None:
        engine = create_async_engine(settings.database_url)
        try:
            async with async_sessionmaker(engine)() as session:
                for title, hour, fmt, kind in (
                    ("Поздний", 17, "online", "webinar"),
                    ("Другой формат", 8, "offline", "webinar"),
                    ("Другой день", 31, "online", "webinar"),
                    ("Другой тип", 6, "online", "conference"),
                    ("Ранний", 10, "online", "webinar"),
                ):
                    start = day + timedelta(hours=hour)
                    session.add(EventModel(
                        source="seed", title=title, description="", format=fmt, city="any",
                        level="any", start_at=start, date=start.date().isoformat(),
                        event_type=kind, tech_stack=[], embedding=GO,
                    ))
                await session.commit()
        finally:
            await engine.dispose()

    asyncio.run(seed())
    with TestClient(create_app(settings)) as client:
        container = client.app.state.container
        container.clock = Mock(now=lambda: day - timedelta(days=1))
        extract = AsyncMock(return_value=SearchFilters.model_validate(saved["answer"]))
        container.llm = Mock(structured_output=extract)
        embed = AsyncMock(return_value=GO)
        container.embedding = Mock(embed_text=embed)
        for _ in range(2):
            response = client.get("/api/v1/events/nl-search", params={"q": saved["phrase"]})
            response.raise_for_status()
            assert [x["title"] for x in response.json()["results"]] == ["Ранний", "Поздний"]
        extract.assert_awaited_once()
        embed.assert_not_awaited()
