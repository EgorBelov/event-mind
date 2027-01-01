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


async def test_bot_replacement_preserves_undo(monkeypatch: pytest.MonkeyPatch) -> None:
    from eventmind.interfaces.bot.keyboards import feedback_keyboard

    sent = AsyncMock()
    monkeypatch.setattr(handlers, "send", sent)
    message = MagicMock(spec=Message)
    message.chat = SimpleNamespace(id=42)
    message.edit_reply_markup = AsyncMock()
    api = AsyncMock()
    api.interact.return_value = True
    version = "a" * 24
    key = feedback_keyboard(8, feed_id=version).inline_keyboard[0][2]
    callback = SimpleNamespace(message=message, data=key.callback_data, answer=AsyncMock())
    await handlers.on_feedback(callback, api)
    choices = sent.call_args.kwargs["reply_markup"].inline_keyboard
    callback.data = choices[3][0].callback_data
    assert callback.data == f"reason:8:practice:{version}"
    await handlers.on_hide_reason(callback, api)
    callback.data = sent.call_args.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
    assert callback.data == f"replace:8:{version}"
    api.replacement.return_value = None
    await handlers.on_replace(callback, api)
    assert "по-прежнему скрыта" in sent.call_args.args[1]
    api.replacement.return_value = {
        "detail": "Ещё один вариант",
        "item": {"event_id": 9, "feed_id": "b" * 24, "title": "Пишем на Python",
                 "reasons": ["По этой теме есть практикум."], "score": 8.29},
    }
    await handlers.on_replace(callback, api)
    api.replacement.assert_called_with("42", 8, version)
    text = sent.call_args.args[1]
    assert "практикум" in text and "8.29" not in text and version not in text
    undo = message.edit_reply_markup.call_args.kwargs["reply_markup"]
    assert undo.inline_keyboard[0][0].callback_data == "reason:8:undo"
    api.interact.assert_awaited_once()


async def test_week_in_telegram(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = AsyncMock()
    monkeypatch.setattr(handlers, "send", sent)
    message = SimpleNamespace(chat=SimpleNamespace(id=42), text="Моя неделя")
    api = AsyncMock()
    await handlers.week_plan(message, api)
    api.week.assert_not_called()
    assert "Пример" in sent.call_args.args[1] or "Например" in sent.call_args.args[1]
    message.text = ("Моя неделя 140 минут\nТемы Python, базы данных\nПерерыв 20 минут\n"
                    "25.12.2099 18:00 21:00\nВремя +05:00\n27.12.2099 18:00 20:00")
    api.week.return_value = {"detail": "На занятия уйдёт 90 мин. из 140 мин.", "steps": [
        {"title": "Python <начало>", "when": "25.12.2099, 18:00 – 19:30 по вашему времени",
         "reason": "В программе есть Python.", "location": "Онлайн", "source_url": None},
    ]}
    await handlers.week_plan(message, api)
    api.week.assert_awaited_once_with("42", {
        "budget_minutes": 140, "break_minutes": 20, "skills": ["Python", "базы данных"],
        "windows": [
            {"start": "2099-12-25T18:00:00+05:00", "end": "2099-12-25T21:00:00+05:00"},
            {"start": "2099-12-27T18:00:00+05:00", "end": "2099-12-27T20:00:00+05:00"},
        ],
    })
    text = sent.call_args.args[1]
    assert "Python &lt;начало&gt;" in text and "Онлайн" in text
    api.week.return_value = None
    await handlers.week_plan(message, api)
    assert "Не удалось составить" in sent.call_args.args[1]


@pytest.mark.parametrize(("response", "expected"), [
    (None, "Общая лента"), ([], "пока нет"),
    ([{"event_id": 8, "title": "Разбор примеров", "feed_id": "a" * 24}], "Разбор примеров"),
])
async def test_task_feed(monkeypatch: pytest.MonkeyPatch, response, expected) -> None:
    sent = AsyncMock()
    monkeypatch.setattr(handlers, "send", sent)
    message = SimpleNamespace(chat=SimpleNamespace(id=42), text="Задача: ускорить поиск")
    api = AsyncMock()
    api.task_feed.return_value = response
    await handlers.task_feed(message, api)
    api.task_feed.assert_awaited_once_with("42", "ускорить поиск", new_topic=False)
    assert expected in sent.call_args.args[1]
    message.text = "/task"
    await handlers.task_feed(message, api)
    assert "500 знаков" in sent.call_args.args[1]
    api.task_feed.assert_awaited_once()


async def test_new_topic_russian_shortcut(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(handlers, "send", AsyncMock())
    message = SimpleNamespace(chat=SimpleNamespace(id=42), text="Новая тема — анализ данных")
    api = AsyncMock()
    api.task_feed.return_value = []
    await handlers.task_feed(message, api)
    api.task_feed.assert_awaited_once_with("42", "анализ данных", new_topic=True)


async def test_search_empty_failure_and_relaxation(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = AsyncMock()
    monkeypatch.setattr(handlers, "send", sent)
    monkeypatch.setattr(handlers, "render_event_card", lambda item: "Карточка")
    message = MagicMock(spec=Message)
    api = AsyncMock()
    await handlers._run_search(message, "я" * 501, api)
    api.nl_search.assert_not_called()
    api.nl_search.return_value = None
    await handlers._run_search(message, "запрос", api)
    assert "Не удалось" in sent.call_args.args[1]
    api.nl_search.return_value = {"results": []}
    await handlers._run_search(message, "запрос", api)
    assert "Ничего не нашлось" in sent.call_args.args[1]
    api.nl_search.return_value = {
        "results": [{"id": 3}], "relaxed": True, "notice": "Тема может отличаться.",
    }
    await handlers._run_search(message, "запрос", api)
    assert sent.call_args_list[-2].args[1] == "Тема может отличаться."
