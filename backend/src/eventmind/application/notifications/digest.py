"""Рендер дайджеста рекомендаций в канал-агностичный NotificationMessage."""
from __future__ import annotations

from html import escape

from eventmind.application.ports.notifications import NotificationMessage
from eventmind.application.recommender.use_cases import RecommendationItem
from eventmind.domain.events.labels import FORMATS, place, public_text


def _meta(item: RecommendationItem) -> str:
    return ", ".join(filter(None, (item.date, place(item.city), FORMATS.get(item.format, ""))))


def _line(item: RecommendationItem) -> str:
    bits = [public_text(item.title, "Встреча")]
    meta = _meta(item)
    if meta:
        bits.append(f"({meta})")
    return " ".join(bits)


def build_digest_message(
    items: list[RecommendationItem], *, unsubscribe_url: str | None
) -> NotificationMessage:
    """Собрать сообщение дайджеста (subject + text + html + payload)."""
    subject = "Подборка рекомендаций от EventMind"

    text_lines = [
        f"• {_line(it)}" + (f"\n  {it.source_url}" if it.source_url else "") for it in items
    ]
    text = "Ваши персональные IT-события:\n\n" + "\n".join(text_lines)
    if unsubscribe_url:
        text += f"\n\n—\nОтписаться: {unsubscribe_url}"

    html_items = "".join(
        f'<li><a href="{escape(it.source_url or "#")}">'
        f'{escape(public_text(it.title, "Встреча"))}</a>'
        f'<br><span style="color:#666;font-size:13px">'
        f'{escape(_meta(it))}'
        f"</span></li>"
        for it in items
    )
    unsub = (
        f'<p style="color:#999;font-size:12px">EventMind · '
        f'<a href="{escape(unsubscribe_url)}">отписаться</a></p>'
        if unsubscribe_url
        else ""
    )
    html = (
        '<div style="font-family:system-ui,Arial,sans-serif;color:#222">'
        "<h2>Ваши персональные IT-события</h2>"
        f"<ul>{html_items}</ul><hr>{unsub}</div>"
    )

    event_items: list[dict[str, object]] = [
        {"event_id": it.event_id, "title": it.title, "source_url": it.source_url}
        for it in items
    ]
    return NotificationMessage(
        subject=subject,
        text=text,
        html=html,
        unsubscribe_url=unsubscribe_url,
        items=event_items,
    )
