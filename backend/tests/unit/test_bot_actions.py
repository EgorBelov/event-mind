"""Обработчики Telegram без отправки сообщений в настоящий чат."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram.types import Message

from eventmind.interfaces.bot import handlers


async def test_hide_cancel_and_undo_for_linked_account(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = AsyncMock()
    monkeypatch.setattr(handlers, "send", sent)
    message = MagicMock(spec=Message)
    message.chat = SimpleNamespace(id=42)
    message.edit_reply_markup = AsyncMock()
    callback = SimpleNamespace(message=message, data="hide:8", answer=AsyncMock())
    api = AsyncMock()
    api.interact.return_value = True
    await handlers.on_feedback(callback, api)
    assert "интересы останутся прежними" in sent.call_args.args[1]
    callback.data = "reason:8:cancel"
    await handlers.on_hide_reason(callback, api)
    api.interact.assert_not_called()
    callback.data = "reason:8:time"
    await handlers.on_hide_reason(callback, api)
    api.interact.assert_awaited_once_with("42", 8, "hide", reason="time")
    api.register.assert_not_called()
    callback.data = "reason:8:undo"
    await handlers.on_hide_reason(callback, api)
    api.interact.assert_called_with("42", 8, "unhide", reason=None)


async def test_free_time_message_renders_a_russian_card(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = AsyncMock()
    monkeypatch.setattr(handlers, "send", sent)
    message = SimpleNamespace(chat=SimpleNamespace(id=42), text="Свободна 01.05.2099 18:00 21:00")
    api = AsyncMock()
    api.available_events.return_value = [{
        "event_id": 8, "title": "Практикум", "format": "offline", "labels": {"format": "Очно"},
        "start_at": "2099-05-01T15:00:00Z", "end_at": "2099-05-01T18:00:00Z",
    }]
    await handlers.available_feed(message, api)
    api.available_events.assert_awaited_once_with(
        "42", "2099-05-01T18:00:00+03:00", "2099-05-01T21:00:00+03:00"
    )
    text = sent.call_args.args[1]
    assert "Очно" in text and "18:00 – 21:00 мск" in text and "offline" not in text
