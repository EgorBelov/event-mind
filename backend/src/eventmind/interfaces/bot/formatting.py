"""Чистые хелперы рендеринга карточек для бота (без aiogram — тестируемо).

Портирует локализацию дат и ссылку на источник из `legacy/app/bot/utils.py`,
но работает с dict'ами, которые бот получает от API (`EventDetailResponse`/
`RecommendationResponse`).
"""
from __future__ import annotations

import html
import re
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

_DEFAULT_TZ = ZoneInfo("Europe/Moscow")
_MONTHS_RU_GEN = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)


def esc(value: Any) -> str:
    """Экранировать произвольное значение под HTML parse_mode Telegram."""
    return html.escape("" if value is None else str(value))


def to_plain(text: str) -> str:
    """HTML → plain: снять теги и развернуть сущности (для fallback)."""
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def parse_free_time(value: str) -> tuple[datetime, datetime]:
    day, begin, finish = value.split()
    start = datetime.strptime(f"{day} {begin}", "%d.%m.%Y %H:%M").replace(tzinfo=_DEFAULT_TZ)
    end = datetime.strptime(f"{day} {finish}", "%d.%m.%Y %H:%M").replace(tzinfo=_DEFAULT_TZ)
    if start >= end:
        raise ValueError("Окончание должно быть позже начала")
    return start, end


def format_event_date(event: dict[str, Any], tz: ZoneInfo = _DEFAULT_TZ) -> str:
    """Дата события для карточки.

    Приоритет — `start_at` (ISO от нормализатора) с локализацией в TZ. Если
    время нулевое (источник его не дал — 00:00 UTC), показываем только дату,
    чтобы не выдумывать «03:00 MSK». Иначе — `date` как есть, а голый ISO
    переводим в человеческий вид.
    """
    raw_iso = event.get("start_at")
    if raw_iso:
        try:
            dt = datetime.fromisoformat(str(raw_iso))
            time_known = event.get("time_precision") == "time" or bool(
                dt.hour or dt.minute or dt.second
            )
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=ZoneInfo("UTC"))
            local = dt.astimezone(tz)
            month = _MONTHS_RU_GEN[local.month - 1]
            if time_known:
                zone = "мск" if tz == _DEFAULT_TZ else local.strftime("%z")
                label = f"{local.day} {month} {local.year}, {local:%H:%M}"
                if event.get("end_at"):
                    end = datetime.fromisoformat(str(event["end_at"])).astimezone(tz)
                    if end.date() != local.date():
                        label += f" – {end.day} {_MONTHS_RU_GEN[end.month - 1]} {end.year}, "
                    else:
                        label += " – "
                    label += f"{end:%H:%M}"
                return f"{label} {zone}"
            return f"{local.day} {month} {local.year}"
        except (ValueError, TypeError):
            pass

    raw_date = str(event.get("date") or "").strip()
    if not raw_date:
        return "—"
    try:
        d = datetime.fromisoformat(raw_date).date()
        label = f"{d.day} {_MONTHS_RU_GEN[d.month - 1]} {d.year}"
        return label + (" · время уточняется" if event.get("time_precision") == "day" else "")
    except ValueError:
        return raw_date


def event_url_line(event: dict[str, Any], label: str = "🔗 Открыть на источнике") -> str:
    """HTML-строка со ссылкой на источник, либо пустая. href экранируется."""
    url = str(event.get("source_url") or "").strip()
    if not url:
        return ""
    return f'\n<a href="{html.escape(url, quote=True)}">{html.escape(label)}</a>'


def render_event_card(event: dict[str, Any]) -> str:
    """Собрать HTML-карточку события для сообщения бота."""
    lines = [f"<b>{esc(event.get('title'))}</b>"]
    meta: list[str] = [f"📅 {esc(format_event_date(event))}"]
    labels = event.get("labels") or {}
    for key, icon in (("city", "📍"), ("format", "💻"), ("event_type", "🏷"), ("level", "🎓")):
        if labels.get(key):
            meta.append(f"{icon} {esc(labels[key])}")
    lines.append(" · ".join(meta))

    summary = str(event.get("summary") or event.get("description") or "").strip()
    if summary:
        clipped = summary[:400] + ("…" if len(summary) > 400 else "")
        lines.append(esc(clipped))

    topics = labels.get("topics") or []
    if isinstance(topics, list) and topics:
        lines.append(" · ".join(esc(t) for t in topics[:6]))

    line = event_url_line(event)
    card = "\n".join(lines)
    reasons = event.get("reasons")
    if isinstance(reasons, list) and reasons:
        card += f"\n<i>{esc(reasons[0])}</i>"
    return card + line


# ── профиль, настройки, «Подробнее» (B2/B3) ───────────────────────────────────
_LEVELS = {"junior": "начинающий", "middle": "с опытом", "senior": "опытный"}
_FORMATS = {"online": "онлайн", "offline": "очно", "hybrid": "очно и онлайн"}


def render_profile(profile: dict[str, Any]) -> str:
    """«Как система вас видит» — выжимка профиля «о себе»."""
    if profile.get("is_empty"):
        return "Профиль пока пуст — расскажите о себе: /settings → «✏️ О себе»."
    lines = ["<b>Как я вас понял</b>"]
    names = profile.get("labels") or {}
    if role := names.get(profile.get("role")):
        lines.append(f"👤 {esc(role)}")
    level = _LEVELS.get(str(profile.get("level") or ""))
    if level:
        lines.append(f"📈 Уровень: {level}")
    for key, label in (
        ("stack", "🧰 Технологии"),
        ("interests", "✅ Интересно"),
        ("anti_interests", "🚫 Не интересно"),
        ("goals", "🎯 Цели"),
        ("skill_gaps", "🧭 Что можно изучить"),
    ):
        values = profile.get(key) or []
        if isinstance(values, list) and values:
            words = values if key == "goals" else [names.get(v, "") for v in values]
            if any(words):
                lines.append(f"{label} — {esc(', '.join(filter(None, words)))}")
    return "\n".join(lines)


def quiet_label(start: int, end: int) -> str:
    """Часы отправки хранятся в UTC. В интерфейсе бота используем Москву."""
    return f"{(start + 3) % 24:02d}:00–{(end + 3) % 24:02d}:00 мск"


def render_settings(settings: dict[str, Any], profile: dict[str, Any] | None) -> str:
    city = settings.get("city_name") or "не важно"
    fmt = _FORMATS.get(str(settings.get("preferred_format") or ""), "не важно")
    digest = {"daily": "ежедневно", "weekly": "еженедельно", "off": "выключена"}.get(
        str(settings.get("digest_frequency")), "не задана"
    )
    start, end = settings.get("quiet_hours_start"), settings.get("quiet_hours_end")
    quiet = (
        quiet_label(start, end) if start is not None and end is not None else "выключены"
    )
    lines = [
        "<b>Настройки</b>",
        f"📍 Город: {esc(city)}",
        f"💻 Формат: {fmt}",
        f"📬 Подборка — {digest}",
        f"🔕 Тихие часы: {quiet}",
    ]
    if profile is not None:
        about = str(profile.get("about") or "").strip()
        clipped = about[:300] + ("…" if len(about) > 300 else "")
        lines.append(f"✏️ О себе: {esc(clipped) if about else '— не заполнено'}")
    return "\n".join(lines)


def render_explain(explanation: dict[str, Any]) -> str:
    """«📖 Подробнее»: заголовок, пересказ, почему рекомендовано, ссылка."""
    event = explanation.get("event") or {}
    lines = [f"<b>{esc(event.get('title'))}</b>", f"📅 {esc(format_event_date(event))}"]
    summary = str(explanation.get("summary") or "").strip()
    if summary:
        lines.append("")
        lines.append(esc(summary))
    source = explanation.get("reason_source")
    if source == "unavailable":
        lines.append("Мы больше не храним объяснение для этой подборки.")
    reasons = explanation.get("reasons") or []
    if isinstance(reasons, list) and reasons:
        lines.append("")
        title = "По текущему профилю" if source == "current" else "Почему рекомендовано"
        lines.append(f"<b>{title}</b>")
        lines.extend(f"• {esc(r)}" for r in reasons)
    lines.extend(esc(r) for r in explanation.get("order_reasons") or [])
    return "\n".join(lines) + event_url_line(event)


def next_feed_page(
    items: list[dict[str, Any]], shown: set[int], page_size: int
) -> tuple[list[dict[str, Any]], int]:
    """Следующая порция ленты без уже показанного: (порция, сколько ещё осталось).

    Оценённое уходит из выдачи (сервер его исключает), поэтому смещение по
    индексу «съезжало» бы — фильтруем по множеству показанных id.
    """
    fresh = [it for it in items if int(it["event_id"]) not in shown]
    return fresh[:page_size], max(0, len(fresh) - page_size)


def render_agent_text(reply: dict[str, Any]) -> str:
    """Текст ответа агента (экранированный). Предложенное изменение уже входит
    в текст — под ним бот ставит кнопки «Да / Нет»."""
    text = str(reply.get("text") or "").strip()
    return esc(text) if text else "Готово."


def parse_week(value: str) -> dict[str, Any]:
    """Даты и локальное время из сообщения. Все правила подбора остаются на сервере."""
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Нет расписания")
    header = re.fullmatch(r"(?:моя неделя|/week)\s+(\d{1,5})\s*(?:минут[ыа]?|мин\.?)?",
                          lines[0], re.I)
    if not header:
        raise ValueError("Укажите общее время занятий")
    offset = "+03:00"
    pause = 15
    skills: list[str] = []
    periods = []
    for line in lines[1:]:
        if match := re.fullmatch(r"темы[: ]+(.+)", line, re.I):
            skills = [s.strip() for s in match[1].split(",") if s.strip()]
        elif match := re.fullmatch(r"перерыв[: ]+(\d{1,4})\s*(?:минут[ыа]?|мин\.?)?", line, re.I):
            pause = int(match[1])
        elif match := re.fullmatch(r"время[: ]+(\+(?:0[2-9]|1[0-2]):00)", line, re.I):
            offset = match[1]
        else:
            periods.append(parse_free_time(line))
    if not 1 <= len(periods) <= 7:
        raise ValueError("Укажите от одного до семи периодов")
    return {
        "budget_minutes": int(header[1]), "break_minutes": pause, "skills": skills,
        "windows": [
            {"start": a.strftime("%Y-%m-%dT%H:%M:00") + offset,
             "end": b.strftime("%Y-%m-%dT%H:%M:00") + offset}
            for a, b in periods
        ],
    }
