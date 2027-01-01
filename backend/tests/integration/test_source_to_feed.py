"""Один аккаунт от импорта до подтверждения. Без сети, с ответами Flash."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from eventmind.application.ingestion.normalizer import EventNormalizer
from eventmind.application.ingestion.schemas import NormalizedEvent
from eventmind.application.ingestion.use_cases import LoadSource, NormalizeRawEvents
from eventmind.application.ports.llm import LLMUnavailable, StructuredResult
from eventmind.application.ports.sources import RawEventDraft
from eventmind.config import Settings
from eventmind.infrastructure.db.models import EventModel, RawEventModel
from eventmind.interfaces.api.app import create_app
from eventmind.interfaces.bot.formatting import render_explain
from tests.integration.test_agent_api import _call, _use_llm
from tests.integration.test_bot_api import CHAT_ID, _key, _link_account
from tests.integration.test_ingestion_pipeline import (
    CONFIG,
    FakeEmbedding,
    FakeQueue,
    FakeSource,
    _factory,
)

FLASH = json.loads(Path(__file__).with_name("stage3_flash.json").read_text())
ROOT = "/api/v1"


class FixedEmbedding(FakeEmbedding):
    async def embed_once(self, text: str) -> list[float]:
        return await self.embed_text(text)


@pytest.mark.usefixtures("clean_tables")
async def test_import_to_saved(settings: Settings, session_factory: async_sessionmaker) -> None:
    draft = RawEventDraft(
        title="Практикум по серверной разработке",
        raw_description="15 марта 2030 года с 18:00 до 19:00 по Москве онлайн разберём обработку "
        "запросов и напишем серверное приложение на Python. Для начинающих разработчиков.",
        source_url="https://example.org/server",
    )
    missing = RawEventDraft(
        title="Индексы баз данных", raw_description="Обсудим выбор индексов.",
        source_url="https://example.org/index",
    )
    factory = _factory(session_factory)
    source = FakeSource([draft, missing])
    load = LoadSource(factory, FakeQueue())
    assert (await load.execute(source)).added == 2
    assert (await load.execute(source)).duplicates == 2

    async def extract(messages, schema, **kwargs):
        if draft.title in messages[-1].content:
            return StructuredResult(schema(**FLASH["event"]["tools"][0]["args"]), "deepseek")
        assert missing.title in messages[-1].content
        return StructuredResult(NormalizedEvent(topics=["databases"]), "fixture")

    gateway = AsyncMock()
    gateway.structured_output_result.side_effect = extract
    result = await NormalizeRawEvents(
        factory, EventNormalizer(gateway), FakeEmbedding(), CONFIG
    ).execute()
    assert (result.events_created, result.incomplete, result.failed) == (1, 1, 0)
    async with session_factory() as session:
        event = (await session.scalars(select(EventModel))).one()
        assert event.date == "2030-03-15" and event.tech_stack == ["Python"]
        assert await session.scalar(select(RawEventModel.semantic_topics).where(
            RawEventModel.source_url == missing.source_url
        ))
        eid = event.id

    settings.search_hybrid_enabled = False
    with TestClient(create_app(settings)) as client:
        client.app.state.container.embedding = FixedEmbedding()
        _link_account(client, settings, "source@example.org")
        client.app.state.container.clock = Mock(now=lambda: datetime(2030, 3, 14, tzinfo=UTC))
        profile = ROOT + "/users/me/profile"
        tool = FLASH["agent"]["tools"][0]
        _use_llm(client, [_call(tool["name"], **tool["args"]), LLMUnavailable("down")])
        message = ROOT + "/agent/messages"
        answer = client.post(message, json={
            "message": "Добавь в мои интересы серверную разработку."
        }).json()
        assert not client.get(profile).json()["interests"]
        assert client.post(ROOT + "/agent/confirm", json={
            "action_id": answer["pending"]["id"], "approve": True,
        }).is_success
        assert client.get(profile).json()["interests"] == ["backend"]
        failed = client.post(message, json={"message": "Убери мои интересы"}).json()
        assert failed["degraded"] and client.get(profile).json()["interests"] == ["backend"]

        chat = {"chat_id": CHAT_ID}
        key = _key(settings)
        feed = ROOT + "/recommendations"
        web = client.get(feed).json()
        assert web == client.get(
            ROOT + "/bot/recommendations", params=chat, headers=key
        ).json()
        assert [x["event_id"] for x in web] == [eid]
        version = web[0]["feed_id"]
        task = {"task": "Научиться писать серверные приложения"}
        once = client.post(feed + "/task", json=task).json()
        assert [x["event_id"] for x in once] == [eid]
        plan = {
            "windows": [{
                "start": "2030-03-15T18:00:00+03:00", "end": "2030-03-15T19:00:00+03:00"
            }],
            "skills": ["Python"], "budget_minutes": 60,
        }
        week = client.post(feed + "/week", json=plan).json()
        assert [x["event_id"] for x in week["steps"]] == [eid]
        short = client.post(feed + "/week", json={**plan, "budget_minutes": 59})
        assert short.json()["steps"] == []
        assert client.get(feed).json() == web
        # При недоступной модели поиск использует полнотекстовый индекс.
        client.app.state.container.llm = AsyncMock(
            structured_output=AsyncMock(side_effect=LLMUnavailable("down")),
            complete=AsyncMock(side_effect=LLMUnavailable("down")),
        )
        # Доступность каталога и плана не зависит от текстовой модели.
        assert client.get(feed).json() == web
        assert client.post(feed + "/week", json=plan).json() == week
        bot_feed = ROOT + "/bot/recommendations"
        assert client.post(
            bot_feed + "/week", params=chat, headers=key, json=plan
        ).json() == week
        for url, params, headers in [(feed, {}, {}), (bot_feed, chat, key)]:
            response = client.post(url + "/task", json=task, params=params, headers=headers)
            assert response.is_success and [x["event_id"] for x in response.json()] == [eid]
            short = client.post(url + "/week", json={**plan, "budget_minutes": 59},
                                params=params, headers=headers)
            assert short.json()["steps"] == []
        assert client.get(feed).json() == web
        client.app.state.container.llm.structured_output.assert_not_awaited()
        client.app.state.container.llm.complete.assert_not_awaited()
        # Два экспериментальных режима также обязаны пережить сбой.
        client.app.state.container.settings.reco_task_utility = True
        client.app.state.container.settings.search_utility = True
        batch = AsyncMock(side_effect=LLMUnavailable("down"))
        client.app.state.container.llm.structured_output_result = batch
        fallback_task = client.post(feed + "/task", json=task).json()
        assert [x["event_id"] for x in fallback_task] == [eid]
        for term, expected in [("Практикум", [eid]), ("несуществующийтермин", [])]:
            found = client.get(ROOT + "/events/nl-search", params={"q": term}).json()
            assert [x["id"] for x in found["results"]] == expected
        batch.assert_awaited_once()
        assert client.post(feed + "/week", json=plan).json() == week
        assert client.post(ROOT + "/bot/interactions", headers=key, json={
            **chat, "event_id": eid, "action": "save",
        }).is_success
        assert client.get(feed).json() == []
        assert client.get(ROOT + "/saved").json()["items"][0]["id"] == eid
        explanation = client.get(
            ROOT + f"/events/{eid}/explain", params={"feed_id": version}
        ).json()
        assert explanation["reason_source"] == "feed"
        assert explanation["summary_source"] == "description"
        assert explanation["reasons"] == web[0]["reasons"]
        assert client.delete(ROOT + f"/saved/{eid}").is_success
        assert client.get(feed).json()[0]["event_id"] == eid
        hidden = {"event_id": eid, "action": "hide", "scope": "event", "reason": "time"}
        assert client.post(ROOT + "/interactions", json=hidden).is_success
        swap = client.get(feed + f"/{eid}/replacement", params={"feed_id": version})
        assert swap.json()["item"] is None
        assert client.post(ROOT + "/interactions", json={
            "event_id": eid, "action": "unhide", "scope": "event",
        }).is_success
        assert client.get(feed).json()[0]["event_id"] == eid
        assert client.put(profile, json={
            "interests": ["frontend"], "anti_interests": ["backend"], "about": "",
        }).is_success
        assert client.get(ROOT + "/bot/recommendations", params=chat, headers=key).json() == []

        bot_url = ROOT + f"/bot/events/{eid}/explain"
        old = client.get(bot_url, params={**chat, "feed_id": version}, headers=key).json()
        assert old == explanation
        assert old["reasons"] and all(r in render_explain(old) for r in old["reasons"])
        current = client.get(bot_url, params=chat, headers=key).json()
        assert current == client.get(ROOT + f"/events/{eid}/explain").json()
        assert current["reason_source"] == "current"
        assert "не интересно" in render_explain(current)
        assert "По текущему профилю" in render_explain(current)
        missing = client.get(bot_url, params={**chat, "feed_id": "0" * 24}, headers=key).json()
        assert missing["reason_source"] == "unavailable" and not missing["reasons"]
        assert "больше не храним" in render_explain(missing)
