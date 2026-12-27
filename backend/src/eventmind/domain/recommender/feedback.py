"""Явная причина относится только к одной скрываемой встрече."""
from typing import Literal

HideReason = Literal["time", "known", "hard", "practice", "topic"]


def check_feedback(action: str, reason: HideReason | None, scope: str | None) -> None:
    if action not in {"view", "like", "save", "dislike", "hide", "unhide"}:
        raise ValueError("Неизвестное действие")
    if (action in {"hide", "unhide"}) != (scope == "event") or scope not in {None, "event"}:
        raise ValueError("Скрыть или вернуть можно только одну встречу")
    if reason is not None and action != "hide":
        raise ValueError("Причину можно указать только при скрытии встречи")
