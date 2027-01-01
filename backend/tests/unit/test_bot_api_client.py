"""Unit: BotApiClient против httpx.MockTransport (без живого API).

Проверяем маппинг эндпоинтов, проброс X-API-Key и деградацию на ошибках.
"""

from __future__ import annotations

import json

import httpx
import pytest

from eventmind.interfaces.bot.api_client import BotApiClient


class _Recorder:
    def __init__(self, responder: object) -> None:
        self.requests: list[httpx.Request] = []
        self._responder = responder

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._responder(request)  # type: ignore[operator]


def _client_with(
    monkeypatch: pytest.MonkeyPatch, responder: object
) -> tuple[BotApiClient, _Recorder]:
    rec = _Recorder(responder)
    transport = httpx.MockTransport(rec.handler)
    real_init = httpx.AsyncClient.__init__

    def patched_init(self: httpx.AsyncClient, *args: object, **kwargs: object) -> None:
        kwargs["transport"] = transport
        real_init(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx.AsyncClient, "__init__", patched_init)
    return BotApiClient("http://api:8000", "secret"), rec


async def test_confirm_link_success(monkeypatch: pytest.MonkeyPatch) -> None:
    client, rec = _client_with(
        monkeypatch,
        lambda req: httpx.Response(200, json={"detail": "Telegram привязан к аккаунту 7"}),
    )
    ok, detail = await client.confirm_link("tok-1", "555")
    assert ok is True
    assert "привязан" in detail and "7" not in detail
    req = rec.requests[0]
    assert req.headers["X-API-Key"] == "secret"
    assert req.url.path == "/api/v1/channels/telegram/confirm"


async def test_confirm_link_bad_token(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with(
        monkeypatch,
        lambda req: httpx.Response(
            400, json={"error": {"code": "token_invalid", "message": "Токен истёк"}}
        ),
    )
    ok, detail = await client.confirm_link("bad", "555")
    assert ok is False
    assert "Ссылка больше не действует" in detail and "токен" not in detail.lower()


async def test_status_linked(monkeypatch: pytest.MonkeyPatch) -> None:
    client, rec = _client_with(
        monkeypatch, lambda req: httpx.Response(200, json={"linked": True, "user_id": 7})
    )
    assert await client.status("555") is True
    assert rec.requests[0].url.params["chat_id"] == "555"


async def test_recommendations_not_linked_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with(
        monkeypatch,
        lambda req: httpx.Response(409, json={"error": {"code": "not_linked", "message": "x"}}),
    )
    assert await client.recommendations("555") == []


async def test_recommendations_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with(
        monkeypatch,
        lambda req: httpx.Response(200, json=[{"event_id": 1, "title": "A"}]),
    )
    items = await client.recommendations("555")
    assert items[0]["event_id"] == 1


async def test_interact_posts_action(monkeypatch: pytest.MonkeyPatch) -> None:
    client, rec = _client_with(monkeypatch, lambda req: httpx.Response(200, json={"status": "ok"}))
    ok = await client.interact("555", 42, "like")
    assert ok is True
    body = rec.requests[0].read().decode()
    assert '"event_id": 42' in body or '"event_id":42' in body


async def test_nl_search_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with(
        monkeypatch,
        lambda req: httpx.Response(200, json={"relaxed": True, "results": [{"id": 3}]}),
    )
    res = await client.nl_search("AI в июне")
    assert res is not None
    assert res["relaxed"] is True
    assert res["results"][0]["id"] == 3


async def test_event_404_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with(monkeypatch, lambda req: httpx.Response(404, json={}))
    assert await client.event(999) is None


async def test_http_error_degrades(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    client, _ = _client_with(monkeypatch, boom)
    assert await client.recommendations("555") == []
    assert await client.status("555") is None


# ── A4: диалоговый агент ──────────────────────────────────────────────────────
async def test_agent_message_posts_chat_and_text(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = {
        "text": "Нашёл",
        "events": [],
        "pending": None,
        "stop_reason": "answer",
        "degraded": False,
    }
    client, rec = _client_with(monkeypatch, lambda req: httpx.Response(200, json=reply))
    assert await client.agent_message("555", "Go в Перми") == reply
    req = rec.requests[0]
    assert req.method == "POST" and req.url.path == "/api/v1/bot/agent/messages"
    assert json.loads(req.read()) == {"chat_id": "555", "message": "Go в Перми"}


@pytest.mark.parametrize("status", [409, 503])
async def test_agent_message_unavailable_returns_none(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    client, _ = _client_with(monkeypatch, lambda req: httpx.Response(status, json={}))
    assert await client.agent_message("555", "привет") is None


async def test_agent_confirm_and_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    client, rec = _client_with(
        monkeypatch, lambda req: httpx.Response(200, json={"text": "✅ Готово"})
    )
    assert await client.agent_confirm("555", "abc", approve=True) == {"text": "✅ Готово"}
    assert await client.agent_reset("555") is True
    confirm, reset = rec.requests
    assert confirm.url.path == "/api/v1/bot/agent/confirm"
    assert json.loads(confirm.read())["approve"] is True
    assert reset.method == "DELETE" and reset.url.params["chat_id"] == "555"


async def test_similar_maps_endpoint_and_degrades(monkeypatch: pytest.MonkeyPatch) -> None:
    client, rec = _client_with(monkeypatch, lambda req: httpx.Response(200, json=[{"id": 2}]))
    assert await client.similar(1) == [{"id": 2}]
    assert rec.requests[0].url.path == "/api/v1/events/1/similar"
    assert rec.requests[0].url.params["limit"] == "3"


async def test_similar_missing_event_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with(monkeypatch, lambda req: httpx.Response(404, json={}))
    assert await client.similar(1) == []


async def test_busy_agent_is_not_a_search_or_registration_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {"error": {"code": "session_busy", "message": "Дождитесь ответа"}}
    client, _ = _client_with(monkeypatch, lambda req: httpx.Response(409, json=body))
    expected = {"stop_reason": "busy", "text": "Дождитесь ответа"}
    assert await client.agent_message("555", "да") == expected
    assert await client.agent_confirm("555", "abc", approve=True) == expected
    assert not await client.agent_reset("555")


@pytest.mark.parametrize("linked", [None, False, True])
async def test_register_only_when_explicitly_unlinked(
    monkeypatch: pytest.MonkeyPatch, linked: bool | None
) -> None:
    from eventmind.interfaces.bot.handlers import _ensure_account

    def respond(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/status"):
            return httpx.Response(200, json={"linked": linked})
        return httpx.Response(200, json={"created": True})

    client, rec = _client_with(monkeypatch, respond)
    assert await _ensure_account(client, "555") is (linked is False)
    assert len(rec.requests) == (2 if linked is False else 1)


async def test_feed_version_is_forwarded_by_keyboard_and_client(monkeypatch: pytest.MonkeyPatch):
    from eventmind.interfaces.bot.keyboards import feedback_keyboard

    version = "ab" * 12
    keyboard = feedback_keyboard(1, feed_id=version)
    callbacks = {btn.callback_data for row in keyboard.inline_keyboard for btn in row}
    assert f"more:1:{version}" in callbacks
    client, rec = _client_with(monkeypatch, lambda req: httpx.Response(200, json={"event": {}}))
    await client.explain("123", 1, feed_id=version)
    assert rec.requests[0].url.params["feed_id"] == version


async def test_hide_reason_is_scoped_to_one_event(monkeypatch: pytest.MonkeyPatch) -> None:
    client, rec = _client_with(monkeypatch, lambda req: httpx.Response(200, json={}))
    assert await client.interact("42", 1, "hide", reason="time")
    assert json.loads(rec.requests[0].content) == {
        "event_id": 1, "chat_id": "42", "action": "hide", "reason": "time", "scope": "event",
    }


async def test_search_distinguishes_failure_from_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = iter([
        httpx.Response(503), httpx.Response(200, text="oops"),
        httpx.Response(200, json={}), httpx.Response(200, json={"results": []}),
    ])
    client, _ = _client_with(monkeypatch, lambda req: next(replies))
    for _ in range(3):
        assert await client.nl_search("запрос") is None
    assert await client.nl_search("запрос") == {"results": []}
