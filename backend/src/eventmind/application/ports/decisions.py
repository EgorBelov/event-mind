"""Одно предложение, привязанное к аккаунту и конкретному содержанию."""
from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Protocol


class StaleProposal(Exception):
    pass


@dataclass(slots=True)
class PendingAction:
    id: str
    tool: str
    arguments: dict[str, Any]
    description: str

    def fingerprint(self) -> str:
        value = json.dumps([self.tool, self.arguments, self.description], sort_keys=True)
        return sha256(value.encode()).hexdigest()

    def reply(self, approve: bool) -> str:
        return "✅ Готово. " + self.description if approve else "Хорошо, ничего не меняю."


class DecisionStore(Protocol):
    async def propose(self, user_id: int, pending: PendingAction, ttl: int) -> None: ...
    async def decline(self, user_id: int, pending: PendingAction) -> None: ...
    async def result(self, user_id: int, action_id: str, approve: bool) -> str | None: ...
    async def reset(self, user_id: int) -> None: ...
