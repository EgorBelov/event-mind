"""Integration: /recommendations (read-only) + /interactions (online-обучение) на pgvector."""
from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from eventmind.config import Settings
from eventmind.infrastructure.db.models import (
    EventModel,
    EventTopicModel,
    InteractionModel,
    TopicModel,
    UserTopicStatModel,
)
from eventmind.interfaces.api.app import create_app

pytestmark = pytest.mark.usefixtures("clean_tables")

NOW = datetime.now(UTC)
VEC = [0.1] * 384


def _seed_events(db_url: str) -> list[int]:
    """Засеять topic backend + 3 события (разное quality) с эмбеддингами."""

    async def _run() -> list[int]:
        engine = create_async_engine(db_url)
        sf = async_sessionmaker(engine, expire_on_commit=False)
        ids: list[int] = []
        async with sf() as s:
            topic = TopicModel(code="backend", title="Backend")
            s.add(topic)
            await s.flush()
            for i, q in enumerate([9, 5, 2], start=1):
                ev = EventModel(
                    source="seed", title=f"Event {i}", description="desc",
                    format="offline", city="moscow", level="middle", date="",
                    start_at=NOW + timedelta(days=i), source_url=f"http://s/{i}",
                    tech_stack=[], quality_score=q, embedding=VEC,
                )
                s.add(ev)
                await s.flush()
                s.add(EventTopicModel(event_id=ev.id, topic_id=topic.id))
                ids.append(ev.id)
            await s.commit()
        await engine.dispose()
        return ids

    return asyncio.run(_run())


async def _count(db_url: str, model: type) -> int:
    engine = create_async_engine(db_url)
    try:
        async with engine.connect() as conn:
            return int((await conn.execute(select(func.count()).select_from(model))).scalar_one())
    finally:
        await engine.dispose()


def _register(client: TestClient, email: str) -> None:
    assert client.post(
        "/api/v1/auth/register", json={"email": email, "password": "password123"}
    ).status_code == 201


def test_recommendations_requires_auth(settings: Settings) -> None:
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/v1/recommendations").status_code == 401


def test_recommendations_cold_start_by_quality(settings: Settings) -> None:
    _seed_events(settings.database_url)
    with TestClient(create_app(settings)) as client:
        _register(client, "reco@example.com")
        resp = client.get("/api/v1/recommendations")
        assert resp.status_code == 200
        items = resp.json()
        assert len(items) == 3
        # cold-start (нет user-embedding) → порядок по quality: Event 1 (q=9) первым
        assert items[0]["title"] == "Event 1"


def test_feedback_learns_and_invalidates_cache(settings: Settings) -> None:
    ids = _seed_events(settings.database_url)
    with TestClient(create_app(settings)) as client:
        _register(client, "learn@example.com")
        assert client.get("/api/v1/recommendations").status_code == 200  # прогрев кэша

        # лайк среднего события — учит модель по теме backend
        resp = client.post(
            "/api/v1/interactions", json={"event_id": ids[1], "action": "like"}
        )
        assert resp.status_code == 200

        # interaction + user_topic_stat записаны
        assert asyncio.run(_count(settings.database_url, InteractionModel)) == 1
        assert asyncio.run(_count(settings.database_url, UserTopicStatModel)) == 1

        # кэш инвалидирован → выдача пересчитана; оценённое событие в ленту не
        # возвращается (D3)
        again = client.get("/api/v1/recommendations")
        assert again.status_code == 200
        assert len(again.json()) == 2
        assert ids[1] not in {it["event_id"] for it in again.json()}


def test_hidden_and_saved_events_leave_the_feed(settings: Settings) -> None:
    ids = _seed_events(settings.database_url)
    with TestClient(create_app(settings)) as client:
        _register(client, "hide@example.com")
        for event_id, action in ((ids[0], "dislike"), (ids[2], "save")):
            resp = client.post(
                "/api/v1/interactions", json={"event_id": event_id, "action": action}
            )
            assert resp.status_code == 200
        # view — только лог, событие остаётся в ленте
        assert client.post(
            "/api/v1/interactions", json={"event_id": ids[1], "action": "view"}
        ).status_code == 200

        items = client.get("/api/v1/recommendations").json()
        assert [it["event_id"] for it in items] == [ids[1]]


@pytest.mark.parametrize("strategy", ["rules", "focused"])
def test_switch_strategy_ignores_previous_feed(settings: Settings, strategy: str) -> None:
    ids = _seed_events(settings.database_url)
    with TestClient(create_app(settings)) as client:
        _register(client, "variants@example.com")
        previous = client.get("/api/v1/recommendations").json()
        assert previous[0]["score"] > 1
        cookies = dict(client.cookies)

    variant = settings.model_copy(update={"reco_strategy": strategy})
    with TestClient(create_app(variant)) as client:
        client.cookies.update(cookies)
        items = client.get("/api/v1/recommendations").json()
        assert [row["event_id"] for row in items] == ids
        assert all(row["score"] <= 1 for row in items)
        assert client.get("/api/v1/recommendations").json() == items
        response = client.post("/api/v1/interactions", json={"event_id": ids[0], "action": "like"})
        assert response.status_code == 200
        after = client.get("/api/v1/recommendations").json()
        assert ids[0] not in [row["event_id"] for row in after]


async def test_mixed_candidates_keep_unembedded_matches_and_respect_filters(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    from eventmind.infrastructure.db.models import UserModel
    from eventmind.infrastructure.recommender.candidate_generator import PgvectorCandidateGenerator

    async with session_factory() as session:
        topic = TopicModel(code="backend", title="Backend")
        user = UserModel()
        session.add_all([topic, user])
        await session.flush()
        for i in range(1, 10):
            event = EventModel(
                id=i, source="fixture", title=f"Event {i}", description="test",
                format="online" if i == 6 else "offline", city="spb", level="any",
                start_at=NOW + timedelta(days=-2 if i == 7 else i),
                quality_score=10 if i < 5 else 1, embedding=VEC if i < 5 else None,
            )
            session.add(event)
            await session.flush()
            if 5 <= i <= 8:
                session.add(EventTopicModel(event_id=i, topic_id=topic.id))
        session.add(InteractionModel(user_id=user.id, event_id=8, action="save"))
        uid = user.id
        await session.commit()

    generator = PgvectorCandidateGenerator(session_factory)
    for vector in (VEC, None):
        small = await generator.generate(
            user_embedding=vector, city="moscow", limit=3, now=NOW,
            exclude_interacted_by=uid, topic_codes=("backend",),
        )
        assert len({ev.id for ev in small}) == 3
        assert any(ev.id == 6 and ev.topics == ["backend"] for ev in small)
        assert any(ev.embedding is not None for ev in small)
        all_events = await generator.generate(
            user_embedding=vector, city="moscow", limit=20, now=NOW,
            exclude_interacted_by=uid, topic_codes=("backend",),
        )
        assert len(all_events) == 7
        assert {ev.id for ev in all_events} == {1, 2, 3, 4, 5, 6, 9}


def test_explain_replays_the_feed_after_feedback(settings: Settings) -> None:
    _seed_events(settings.database_url)
    with TestClient(create_app(settings)) as client:
        _register(client, "version@example.com")
        first = client.get("/api/v1/recommendations").json()[0]
        event_id, version = first["event_id"], first["feed_id"]
        url = f"/api/v1/events/{event_id}/explain"
        assert client.get(url, params={"feed_id": "invalid"}).status_code == 422
        assert client.post(
            "/api/v1/interactions", json={"event_id": event_id, "action": "like"}
        ).status_code == 200
        other = client.get("/api/v1/recommendations").json()[0]
        assert other["feed_id"] != version
        resp = client.get(url, params={"feed_id": version})
        assert resp.status_code == 200
        result = resp.json()
        assert result["reason_source"] == "feed" and result["reasons"] == first["reasons"]
        total = sum(c["value"] for c in result["contributions"])
        assert total == pytest.approx(first["score"], abs=0.0005)
        missing = client.get(url, params={"feed_id": other["feed_id"]}).json()
        assert missing["reason_source"] == "unavailable" and not missing["contributions"]


def test_hide_once_does_not_unlearn_the_topic(settings: Settings) -> None:
    ids = _seed_events(settings.database_url)
    event_id = ids[0]
    with TestClient(create_app(settings)) as client:
        _register(client, "time@example.com")
        assert len(client.get("/api/v1/recommendations").json()) == 3
        path = "/api/v1/interactions"
        payload = {"action": "hide", "event_id": event_id, "scope": "event", "reason": "time"}
        for bad in [{"reason": "wrong"}, {"scope": "profile"}, {"action": "dislike"}]:
            assert client.post(path, json=payload | bad).status_code == 422
        for _ in range(2):
            assert client.post(path, json=payload).status_code == 200
        assert asyncio.run(_count(settings.database_url, InteractionModel)) == 1
        assert asyncio.run(_count(settings.database_url, UserTopicStatModel)) == 0
        remaining = client.get("/api/v1/recommendations").json()
        assert {it["event_id"] for it in remaining} == set(ids[1:])
        assert all(it["topics"] == ["backend"] for it in remaining)
        undo = {"action": "unhide", "event_id": event_id, "scope": "event"}
        for _ in range(2):
            assert client.post(path, json=undo).status_code == 200
        assert asyncio.run(_count(settings.database_url, InteractionModel)) == 0
        assert len(client.get("/api/v1/recommendations").json()) == 3


def test_hide_in_telegram_undo_on_site(settings: Settings) -> None:
    from tests.integration.test_bot_api import CHAT_ID, _key, _link_account

    ids = _seed_events(settings.database_url)
    with TestClient(create_app(settings)) as client:
        _link_account(client, settings, "switch@example.com")
        payload = {"event_id": ids[1], "action": "hide", "reason": "practice", "scope": "event"}
        assert client.post("/api/v1/bot/interactions", json={**payload, "chat_id": CHAT_ID},
                           headers=_key(settings)).status_code == 200
        assert len(client.get("/api/v1/recommendations").json()) == 2

        async def reason() -> str | None:
            engine = create_async_engine(settings.database_url)
            try:
                async with engine.connect() as conn:
                    return await conn.scalar(select(InteractionModel.reason))
            finally:
                await engine.dispose()

        assert asyncio.run(reason()) == "practice"
        undo = {"event_id": ids[1], "action": "unhide", "scope": "event"}
        assert client.post("/api/v1/interactions", json=undo).status_code == 200
        bot = client.get("/api/v1/bot/recommendations", params={"chat_id": CHAT_ID},
                         headers=_key(settings))
        assert len(bot.json()) == 3
        assert client.post("/api/v1/interactions", json={**payload, "event_id": 999999}
                           ).status_code == 422


def test_available_time_applies_before_limit_and_preserves_normal_feed(settings: Settings) -> None:
    from sqlalchemy import update

    from tests.integration.test_bot_api import CHAT_ID, _key, _link_account

    ids = _seed_events(settings.database_url)
    start = NOW + timedelta(days=3)
    end = start + timedelta(hours=2)

    async def set_times() -> None:
        engine = create_async_engine(settings.database_url)
        try:
            async with engine.begin() as conn:
                # Первая встреча без окончания, вторая на секунду длиннее доступного времени.
                for eid, finish in [(ids[1], end + timedelta(seconds=1)), (ids[2], end)]:
                    await conn.execute(
                        update(EventModel).where(EventModel.id == eid)
                        .values(start_at=start, end_at=finish)
                    )
        finally:
            await engine.dispose()

    asyncio.run(set_times())
    settings.reco_candidate_limit = 1
    with TestClient(create_app(settings)) as client:
        _link_account(client, settings, "free@example.com")
        url = "/api/v1/recommendations"
        normal = client.get(url).json()
        assert normal[0]["event_id"] == ids[0]
        window = {"available_from": start.isoformat(), "available_to": end.isoformat()}
        response = client.get(url, params=window)
        assert response.status_code == 200
        [item] = response.json()
        assert item["event_id"] == ids[2] and "укладывается" in item["reasons"][0]
        assert item["feed_id"] != normal[0]["feed_id"]
        bot = client.get(
            "/api/v1/bot/recommendations", params={**window, "chat_id": CHAT_ID},
            headers=_key(settings),
        )
        assert [e["event_id"] for e in bot.json()] == [ids[2]]
        assert client.get(url, params={**window, "available_from": (
            start + timedelta(seconds=1)
        ).isoformat()}).json() == []
        for bad in [
            {"available_from": start.isoformat()},
            {**window, "available_to": start.isoformat()},
            {**window, "available_from": start.replace(tzinfo=None).isoformat()},
            {"available_from": "2021-01-01T10:00Z", "available_to": "2021-01-01T11:00Z"},
        ]:
            assert client.get(url, params=bad).status_code == 422
        assert client.get(url).json() == normal
        assert asyncio.run(_count(settings.database_url, InteractionModel)) == 0


def test_replacement_across_channels_obeys_original_window(settings: Settings) -> None:
    from sqlalchemy import update

    from tests.integration.test_bot_api import CHAT_ID, _key, _link_account

    ids = _seed_events(settings.database_url)
    start = NOW + timedelta(days=1)

    async def schedule() -> None:
        engine = create_async_engine(settings.database_url)
        try:
            async with engine.begin() as conn:
                # Наиболее заметная замена (вторая встреча) не помещается на одну секунду.
                for eid, offset, seconds in zip(ids, [0, 1, 1], [3600, 3601, 3600], strict=True):
                    begin = start + timedelta(hours=offset)
                    await conn.execute(update(EventModel).where(EventModel.id == eid).values(
                        start_at=begin, end_at=begin + timedelta(seconds=seconds),
                    ))
        finally:
            await engine.dispose()

    asyncio.run(schedule())
    settings.reco_result_limit = 1
    with TestClient(create_app(settings)) as client:
        _link_account(client, settings, "replace@example.com")
        window = {"available_from": start.isoformat(),
                  "available_to": (start + timedelta(hours=2)).isoformat()}
        (first,) = client.get("/api/v1/recommendations", params=window).json()
        assert first["event_id"] == ids[0]
        path = f"/recommendations/{ids[0]}/replacement"
        url = "/api/v1" + path
        params = {"feed_id": first["feed_id"]}
        assert client.get(url, params=params).json()["item"] is None
        payload = {"action": "hide", "event_id": ids[0], "scope": "event", "reason": "time"}
        assert client.post("/api/v1/interactions", json=payload).status_code == 200
        assert client.post("/api/v1/interactions", json={**payload, "reason": "topic"}
                           ).status_code == 200
        assert client.get(url, params={"feed_id": "bad"}).status_code == 422
        assert client.get(url, params={"feed_id": "0"*24}).json()["item"] is None
        bot = client.get("/api/v1/bot" + path, params={**params, "chat_id": CHAT_ID},
                         headers=_key(settings))
        assert bot.status_code == 200
        item = bot.json()["item"]
        assert item["event_id"] == ids[2]
        assert item["feed_id"] != first["feed_id"]
        assert item["reasons"][:2] == [
            "Тема та же, а время другое.", "Встреча полностью укладывается в выбранное время",
        ]
        assert client.get(url, params=params).json()["item"]["event_id"] == ids[2]
        assert asyncio.run(_count(settings.database_url, UserTopicStatModel)) == 0
        assert asyncio.run(_count(settings.database_url, InteractionModel)) == 1
        assert client.post("/api/v1/interactions", json={
            "action": "hide", "event_id": ids[2], "scope": "event", "reason": "time",
        }).status_code == 200
        empty = client.get(url, params=params).json()
        assert empty["item"] is None and "выбранное время" in empty["detail"]
        undo = {"event_id": ids[0], "action": "unhide", "scope": "event", "chat_id": CHAT_ID}
        assert client.post("/api/v1/bot/interactions", json=undo,
                           headers=_key(settings)).status_code == 200
        assert client.get(url, params=params).json()["item"] is None


def test_replacement_uses_personal_feed_and_hidden_event(settings: Settings) -> None:
    ids = _seed_events(settings.database_url)
    with TestClient(create_app(settings)) as client:
        url = f"/api/v1/recommendations/{ids[0]}/replacement"
        payload = {"event_id": ids[0], "action": "hide", "reason": "time", "scope": "event"}
        _register(client, "first@example.com")
        params = {"feed_id": client.get("/api/v1/recommendations").json()[0]["feed_id"]}
        assert client.post("/api/v1/interactions", json=payload).status_code == 200
        result = client.get(url, params=params).json()
        assert result["item"]["event_id"] == ids[1]
        assert "уже есть" in result["detail"]
        client.cookies.clear()
        assert client.get(url, params=params).status_code == 401
        _register(client, "second@example.com")
        own = {"feed_id": client.get("/api/v1/recommendations").json()[0]["feed_id"]}
        assert client.get(url, params=own).json()["item"] is None
        assert client.post("/api/v1/interactions", json=payload).status_code == 200
        assert client.get(url, params=params).json()["item"] is None
        assert client.get(url, params=own).json()["item"]["event_id"] == ids[1]


def test_week_both_channels_filter_before_limit_and_preserve_profile(settings: Settings) -> None:
    from sqlalchemy import update

    from tests.integration.test_bot_api import CHAT_ID, _key, _link_account

    ids = _seed_events(settings.database_url)
    day = (NOW + timedelta(days=2)).replace(hour=13, minute=0, second=0, microsecond=0)

    async def schedule() -> None:
        engine = create_async_engine(settings.database_url)
        try:
            async with engine.begin() as conn:
                # Наиболее популярная встреча в разрыве между периодами.
                slots = zip(ids, [12, 0, 24], ["Go", "Python", "Redis"], strict=True)
                for eid, offset, tech in slots:
                    begin = day + timedelta(hours=offset)
                    await conn.execute(update(EventModel).where(EventModel.id == eid).values(
                        start_at=begin, end_at=begin + timedelta(hours=1), tech_stack=[tech],
                        title=f"Практикум {tech}",
                    ))
        finally:
            await engine.dispose()

    asyncio.run(schedule())
    settings.reco_candidate_limit = 2
    periods = []
    for i in [0, 1]:
        begin = day + timedelta(days=i)
        end = begin + timedelta(hours=1)
        periods.append({"start": begin.isoformat(), "end": end.isoformat()})
    body = {"windows": periods, "skills": ["Python", "Redis"], "budget_minutes": 120,
            "break_minutes": 15}
    url = "/api/v1/recommendations/week"
    bot = "/api/v1/bot/recommendations/week"
    with TestClient(create_app(settings)) as client:
        assert client.post(url, json=body).status_code == 401
        _link_account(client, settings, "week@example.com")
        before = client.get("/api/v1/recommendations").json()
        response = client.post(url, json=body)
        assert response.status_code == 200
        plan = response.json()
        assert [step["event_id"] for step in plan["steps"]] == ids[1:]
        assert "Python" in plan["steps"][0]["reason"]
        assert "score" not in response.text and "backend" not in response.text
        other = client.post(bot, params={"chat_id": CHAT_ID}, headers=_key(settings), json=body)
        assert other.json() == plan
        assert client.get("/api/v1/recommendations").json() == before
        assert asyncio.run(_count(settings.database_url, InteractionModel)) == 0
        assert asyncio.run(_count(settings.database_url, UserTopicStatModel)) == 0
        assert client.post(url, json={**body, "skills": []}).json()["steps"] == []
        assert client.post(url, json={**body, "budget_minutes": 59}).json()["steps"] == []
        invalid_cases: list[dict[str, object]] = [
            {"budget_minutes": 0},
            {"windows": []},
            {"break_minutes": -1},
            {"user_id": 1},
            {"windows": periods * 4},
            {"skills": [" "]},
            {"windows": [{"start": "2030-01-03T11:00", "end": "2030-01-03T12:00"}]},
        ]
        for invalid in invalid_cases:
            assert client.post(url, json={**body, **invalid}).status_code == 422
        assert client.post("/api/v1/interactions", json={
            "action": "hide", "event_id": ids[2], "scope": "event",
        }).status_code == 200
        again = client.post(url, json=body).json()
        assert [step["event_id"] for step in again["steps"]] == [ids[1]]

    # Только один кандидат. Тематический поиск должен учитывать и список технологий.
    settings.reco_candidate_limit = 1
    with TestClient(create_app(settings)) as client:
        _register(client, "week-limit@example.com")
        best = client.post(url, json={**body, "skills": ["Redis"]}).json()
        assert [step["event_id"] for step in best["steps"]] == [ids[2]]


def test_task_feed_for_both_channels(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock

    from eventmind.infrastructure.embedding.minilm import SentenceTransformerEmbeddingProvider
    from tests.integration.test_bot_api import CHAT_ID, _key, _link_account

    ids = _seed_events(settings.database_url)
    embed = AsyncMock(return_value=VEC)
    monkeypatch.setattr(SentenceTransformerEmbeddingProvider, "embed_once", embed)
    url = "/api/v1/recommendations/task"
    bot = "/api/v1/bot/recommendations/task"
    body = {"task": "Научиться разделять сервисы"}
    with TestClient(create_app(settings)) as client:
        assert client.post(url, json=body).status_code == 401
        _link_account(client, settings, "task@example.com")
        before = client.get("/api/v1/recommendations").json()
        for bad in ({"user_id": 5}, {"task": "  "}, {"task": "a" * 501}):
            assert client.post(url, json={**body, **bad}).status_code == 422
        embed.assert_not_awaited()
        found = client.post(url, json=body).json()
        assert [x["event_id"] for x in found] == ids
        assert "запросу" in found[0]["reasons"][0]
        other = client.post(bot, params={"chat_id": CHAT_ID}, headers=_key(settings), json=body)
        assert [x["event_id"] for x in other.json()] == ids
        fresh = client.post(url, json={**body, "new_topic": True}).json()
        assert [x["event_id"] for x in fresh] == ids
        assert client.get("/api/v1/recommendations").json() == before
        assert client.post("/api/v1/interactions", json={
            "action": "hide", "event_id": ids[0], "scope": "event", "reason": "time",
        }).status_code == 200
        swap = client.get(
            f"/api/v1/recommendations/{ids[0]}/replacement", params={"feed_id": fresh[0]["feed_id"]}
        ).json()
        assert swap["item"]["event_id"] == ids[1]
        assert client.post("/api/v1/interactions", json={
            "action": "unhide", "event_id": ids[0], "scope": "event",
        }).status_code == 200
        before = client.get("/api/v1/recommendations").json()
        embed.return_value = [-x for x in VEC]
        assert client.post(url, json=body).json() == []
        embed.side_effect = RuntimeError("private")
        failed = client.post(url, json=body)
        assert failed.status_code == 503 and "private" not in failed.text
        assert client.get("/api/v1/recommendations").json() == before
        assert asyncio.run(_count(settings.database_url, InteractionModel)) == 0
        assert asyncio.run(_count(settings.database_url, UserTopicStatModel)) == 0


async def test_task_exclusions_apply_before_pgvector_limit(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    from eventmind.infrastructure.recommender.candidate_generator import PgvectorCandidateGenerator

    async with session_factory() as session:
        topic = TopicModel(code="excluded", title="Не интересует")
        session.add(topic)
        await session.flush()
        for i, vector in enumerate((VEC, None, [0.2, *VEC[1:]], [0.4, *VEC[1:]]), 1):
            session.add(EventModel(
                id=i, source="fixture", title=f"Встреча {i}", description="Описание",
                format="online", city="any", level="any",
                start_at=NOW + timedelta(days=1), embedding=vector,
            ))
        await session.flush()
        session.add(EventTopicModel(event_id=1, topic_id=topic.id))
        await session.commit()

    generator = PgvectorCandidateGenerator(session_factory)
    for excluded, expected in [(None, [1, 2]), ((), [1, 3]), (("excluded",), [3, 4])]:
        result = await generator.generate(
            user_embedding=VEC, city=None, limit=2, now=NOW,
            excluded_topics=excluded or (), require_embedding=excluded is not None,
        )
        assert [e.id for e in result] == expected

    for with_vector, expected_ids in [(False, [3, 2]), (True, [3, 4])]:
        result = await generator.generate(
            user_embedding=VEC, city=None, limit=2, now=NOW, excluded_topics=("excluded",),
            require_embedding=with_vector,
        )
        assert [e.id for e in result] == expected_ids

    async with session_factory() as session:
        first = await session.get(EventModel, 1)
        assert first is not None
        first.tech_stack = [" Docker "]
        await session.commit()
    result = await generator.generate(
        user_embedding=VEC, city=None, limit=2, now=NOW,
        excluded_topics=("docker",), require_embedding=True,
    )
    assert [e.id for e in result] == [3, 4]


def test_saved_and_changed_interests_roundtrip(settings: Settings) -> None:
    """One linked account, warm cache, both directions, no model credentials."""
    from tests.integration.test_bot_api import CHAT_ID, _key, _link_account

    ids = _seed_events(settings.database_url)
    root = "/api/v1"
    bot = root + "/bot"
    profile = root + "/users/me/profile"
    chat = {"chat_id": CHAT_ID}
    key = _key(settings)
    with TestClient(create_app(settings)) as client:
        _link_account(client, settings, "roundtrip@example.com")

        def feed() -> list[int]:
            web = client.get(root + "/recommendations")
            telegram = client.get(bot + "/recommendations", params=chat, headers=key)
            assert web.status_code == telegram.status_code == 200
            assert web.json() == telegram.json()
            return [r["event_id"] for r in web.json()]

        def saved() -> list[int]:
            web = client.get(root + "/saved")
            telegram = client.get(bot + "/saved", params=chat, headers=key)
            assert web.status_code == telegram.status_code == 200
            assert web.json() == telegram.json()
            return [r["id"] for r in web.json()["items"]]

        assert set(feed()) == set(ids)
        assert saved() == []
        action = {"event_id": ids[0], "action": "save"}
        assert client.post(root + "/interactions", json=action).is_success
        assert saved() == [ids[0]]
        assert ids[0] not in feed()
        assert client.delete(bot + f"/saved/{ids[0]}", params=chat, headers=key).is_success
        assert saved() == []
        action["event_id"] = ids[1]
        assert client.post(bot + "/interactions", headers=key, json={**action, **chat}).is_success
        assert saved() == [ids[1]]
        assert client.delete(root + f"/saved/{ids[1]}").is_success
        assert saved() == []
        assert set(feed()) == set(ids)

        blocked = {"about": "", "interests": ["frontend"], "anti_interests": ["backend"]}
        assert client.put(profile, json=blocked).is_success
        other = client.get(bot + "/profile", params=chat, headers=key)
        assert other.json()["anti_interests"] == ["backend"]
        assert feed() == []
        changed = {"about": "", "interests": ["backend"], "anti_interests": []}
        assert client.put(bot + "/profile", headers=key, json={**changed, **chat}).is_success
        assert set(feed()) == set(ids)
        after = client.get(profile).json()
        assert after["interests"] == ["backend"]
        assert after["anti_interests"] == []


def test_repeated_save_is_one_signal(settings: Settings) -> None:
    from tests.integration.test_bot_api import CHAT_ID, _key, _link_account

    event_id = _seed_events(settings.database_url)[0]
    with TestClient(create_app(settings)) as client:
        _link_account(client, settings, "repeat@example.com")
        action = {"event_id": event_id, "action": "save"}
        client.post("/api/v1/interactions", json=action).raise_for_status()
        client.post(
            "/api/v1/bot/interactions", json={**action, "chat_id": CHAT_ID}, headers=_key(settings)
        ).raise_for_status()
        assert client.get("/api/v1/saved").json()["total"] == 1
        assert asyncio.run(_count(settings.database_url, InteractionModel)) == 1


async def _topic_signal(db_url: str) -> float:
    engine = create_async_engine(db_url)
    try:
        async with engine.connect() as conn:
            return float((await conn.execute(select(UserTopicStatModel.alpha))).scalar_one())
    finally:
        await engine.dispose()


def test_save_and_cancel_concurrently(settings: Settings) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from tests.integration.test_bot_api import CHAT_ID, _key, _link_account

    event_id = _seed_events(settings.database_url)[0]
    with TestClient(create_app(settings)) as client, ThreadPoolExecutor(2) as pool:
        _link_account(client, settings, "parallel@example.com")
        action = {"event_id": event_id, "action": "save"}
        web = pool.submit(client.post, "/api/v1/interactions", json=action)
        bot = pool.submit(
            client.post, "/api/v1/bot/interactions",
            json={**action, "chat_id": CHAT_ID}, headers=_key(settings),
        )
        assert web.result().is_success and bot.result().is_success
        assert asyncio.run(_topic_signal(settings.database_url)) == 2
        path = f"/api/v1/saved/{event_id}"
        deletes = list(pool.map(client.delete, [path, path]))
        assert sorted(x.status_code for x in deletes) == [200, 404]
        assert asyncio.run(_topic_signal(settings.database_url)) == 1
        assert client.get("/api/v1/saved").json()["total"] == 0
        client.post("/api/v1/interactions", json=action).raise_for_status()
        assert asyncio.run(_topic_signal(settings.database_url)) == 2


def test_link_accounts_with_same_saved_event(settings: Settings) -> None:
    from tests.integration.test_bot_api import CHAT_ID, _key

    event_id = _seed_events(settings.database_url)[0]
    with TestClient(create_app(settings)) as client:
        _register(client, "merge@example.com")
        action = {"event_id": event_id, "action": "save"}
        client.post("/api/v1/interactions", json=action).raise_for_status()
        chat = {"chat_id": CHAT_ID}
        client.post("/api/v1/bot/register", json=chat, headers=_key(settings)).raise_for_status()
        client.post(
            "/api/v1/bot/interactions", json={**action, **chat}, headers=_key(settings)
        ).raise_for_status()
        token = client.post("/api/v1/channels/telegram/link-token").json()["token"]
        client.post(
            "/api/v1/channels/telegram/confirm",
            json={**chat, "token": token}, headers=_key(settings),
        ).raise_for_status()
        assert asyncio.run(_count(settings.database_url, InteractionModel)) == 1
        assert asyncio.run(_topic_signal(settings.database_url)) == 2


def test_cancel_only_save_disables_random_exploration(settings: Settings) -> None:
    from unittest.mock import patch

    from eventmind.application.recommender import ranker
    from tests.integration.test_bot_api import CHAT_ID, _key, _link_account

    ids = _seed_events(settings.database_url)
    with TestClient(create_app(settings)) as client, patch.object(
        ranker, "thompson_score", wraps=ranker.thompson_score
    ) as sample:
        _link_account(client, settings, "cancel@example.com")

        def feed() -> list[int]:
            response = client.get("/api/v1/recommendations")
            response.raise_for_status()
            return [item["event_id"] for item in response.json()]

        initial = feed()
        assert len(initial) == 3
        sample.assert_not_called()
        client.post(
            "/api/v1/interactions", json={"event_id": ids[0], "action": "save"}
        ).raise_for_status()
        assert ids[0] not in feed()
        assert sample.called
        sample.reset_mock()
        client.delete(
            f"/api/v1/bot/saved/{ids[0]}", params={"chat_id": CHAT_ID}, headers=_key(settings)
        ).raise_for_status()
        assert feed() == initial
        sample.assert_not_called()


def test_profile_excludes_compound_technology_and_display_name(settings: Settings) -> None:
    ids = _seed_events(settings.database_url)

    async def set_stack() -> None:
        engine = create_async_engine(settings.database_url)
        try:
            async with engine.begin() as conn:
                for eid, value in zip(ids, (" Multi / Word ", "Multi Word Pro", "MULTI\\WORD"),
                                      strict=True):
                    await conn.execute(
                        EventModel.__table__.update().where(EventModel.id == eid)
                        .values(tech_stack=[value])
                    )
        finally:
            await engine.dispose()

    asyncio.run(set_stack())
    with TestClient(create_app(settings)) as client:
        _register(client, "exclude@example.com")
        for label, expected in (
            ("Multi Word", [ids[1]]), ("Серверная разработка", []), ("", ids),
        ):
            client.put("/api/v1/users/me/profile", json={
                "about": "", "interests": [], "anti_interests": [label] if label else [],
            }).raise_for_status()
            response = client.get("/api/v1/recommendations")
            response.raise_for_status()
            assert [row["event_id"] for row in response.json()] == expected


async def test_reason_and_week_conditions_precede_sql_limit(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    from dataclasses import replace

    from eval.feed.boundaries import BASE, HOUR, OPTIONS, SPAN, START
    from eval.feed.compare import NOW as clock

    from eventmind.domain.recommender.replacement import replacement_reason
    from eventmind.infrastructure.recommender.candidate_generator import PgvectorCandidateGenerator

    # Одна подходящая карточка на каждую причину после более популярной неподходящей.
    cards = {
        "same": replace(BASE, quality_score=9),
        **OPTIONS,
        "long": replace(BASE, tech_stack=["Second Tool"], end_at=START + 3*HOUR),
        "short": replace(BASE, tech_stack=[" Second / Tool "], quality_score=1),
    }
    ids = {}
    async with session_factory() as session:
        topics = {t: TopicModel(code=t, title=t) for t in ("first", "other")}
        session.add_all(topics.values())
        await session.flush()
        for name, card in cards.items():
            row = EventModel(
                source="test", title=name, description="", city="any", format="online",
                start_at=card.start_at, end_at=card.end_at, tech_stack=card.tech_stack,
                level=card.level if name != "hard" else "any",
                seniority="junior" if name == "hard" else None,
                event_type=card.event_type, quality_score=card.quality_score,
            )
            session.add(row)
            await session.flush()
            ids[name] = row.id
            session.add(EventTopicModel(event_id=row.id, topic_id=topics[card.topics[0]].id))
        await session.commit()

    generator = PgvectorCandidateGenerator(session_factory)
    original = replace(BASE, id=0)
    for reason in OPTIONS:
        result = await generator.generate(
            user_embedding=None, city=None, limit=1, now=clock, replacement_for=(original, reason)
        )
        assert [e.id for e in result] == [ids[reason]]
        assert replacement_reason(original, result[0], reason, now=clock)
    result = await generator.generate(
        user_embedding=None, city=None, limit=1, now=clock, availability=SPAN,
        topic_codes=("second_tool",), max_minutes=60,
    )
    assert [e.id for e in result] == [ids["short"]]
