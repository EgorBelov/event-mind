"""Возобновляемые запросы Q2I. Деньги считаем в миллионных долях юаня."""

import asyncio
import json
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from eval.transfer.live import DEEPSEEK, ROOT, Row
from eval.transfer.search_io import Journal, Pause, append
from eventmind.application.ports.llm import LLMMessage

TEMPORARY = {"InternalServerError", "APITimeoutError", "APIConnectionError", "TimeoutError"}
DIR = ROOT / "semantic"
# 25 минус резерв при остановке search на вызове 5815, округлено вниз.
CAP = 4_550_000
HOLD = 60_000


def request_lines(home: Path = DIR) -> Iterator[str]:
    for path in [home / "requests.jsonl", *sorted(home.glob("requests-*.jsonl"))]:
        if path.exists():
            with path.open() as stream:
                yield from stream


def request_path(home: Path = DIR) -> Path:
    segments = sorted(home.glob("requests-*.jsonl"))
    latest = segments[-1] if segments else home / "requests.jsonl"
    if latest.exists() and latest.stat().st_size >= 45_000_000:
        return home / f"requests-{len(segments)+1:04}.jsonl"
    return latest


def digest(value: Any) -> str:
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def rate(utc_hour: int) -> int:
    # Только гарантированно непиковые часы с запасом до смены тарифа.
    return 1 if 11 <= utc_hour <= 23 else 2


def cost(item: Row, multiplier: int = 2) -> int:
    i, o = item["tokens"]
    if not i or not o:
        return HOLD
    return int(multiplier * (i + 4 * o))


class Session(Journal):
    version: str = "s0000"

    def __init__(self, home: Path = DIR) -> None:
        super().__init__(home=home)
        # Общий потолок журнала не пересчитывается при повторных запусках.
        self.cap = int(os.getenv("Q2I_SEMANTIC_CAP_MICRO", str(CAP)))
        self.checked = -100
        requests = home / "requests.jsonl"
        prices = (
            {
                a["key"]: a.get("multiplier", 1 if i < 417 else 2)
                for i, a in enumerate(map(json.loads, request_lines(home)))
            }
            if requests.exists()
            else {}
        )
        self.spent = sum(cost(v, prices[k]) for k, v in self.done.items())
        if self.settings.llm_provider != "deepseek" or self.settings.llm_model != DEEPSEEK:
            raise Pause("Только DeepSeek Flash")
        # Локальный экземпляр адаптера, без изменения штатных параметров продукта.
        model: Any = self.chain._links[0].model()
        model.max_tokens = 1600

    async def room(self) -> int:
        if self.count - self.checked >= 100:
            key = self.settings.deepseek_api_key.get_secret_value()
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.get(
                    "https://api.deepseek.com/user/balance",
                    headers={"Authorization": "Bearer " + key},
                )
                response.raise_for_status()
                balance = next(
                    Decimal(x["total_balance"])
                    for x in response.json()["balance_infos"]
                    if x["currency"] == "CNY"
                )
            self.checked = self.count
            self.available = int(balance * 1_000_000)
            self.at_check = self.spent
        return min(self.cap - self.spent, self.available - (self.spent - self.at_check))

    async def allow(self) -> None:
        if self.spent + HOLD > getattr(self, "cap", CAP) or (self.path.parent / ".pause").exists():
            raise Pause(f"Пауза. Верхняя оценка {self.spent/1e6:.6f} CNY")

    async def batch(
        self, role: str, repeat: int, system: str, schema: type[BaseModel], payloads: dict[str, str]
    ) -> dict[str, Row]:
        signature = {
            "role": role,
            "system": system,
            "schema": schema.model_json_schema(),
            "repeat": repeat,
        }

        def key(uid: str) -> str:
            suffix = digest([signature, payloads[uid]])
            prefix = f"{role}/{repeat}/{uid}/"
            original = prefix + suffix
            if (
                role in {"judge", "editor", "preliminary"}
                and self.done.get(original, {}).get("status") in TEMPORARY
            ):
                return prefix + "retry/" + suffix
            return original

        tasks = {key(uid): uid for uid in payloads if key(uid) not in self.done}
        while tasks:
            await self.allow()
            room = await self.room()
            if room < HOLD:
                raise Pause("Недостаточно средств на счёте для безопасной отправки")
            keys = list(tasks)[: min(20, room // HOLD)]
            now = datetime.now(UTC)
            multiplier = rate(now.hour)
            for k in keys:
                uid = tasks[k]
                if (
                    len(
                        (
                            system
                            + payloads[uid]
                            + json.dumps(signature["schema"], ensure_ascii=False)
                        ).encode()
                    )
                    > 21000
                ):
                    raise Pause("Слишком длинный запрос для резерва")
                append(
                    request_path(self.path.parent),
                    {
                        "key": k,
                        **signature,
                        "user": payloads[uid],
                        "utc": now.isoformat(),
                        "version": self.version,
                        "multiplier": multiplier,
                    },
                )
            await asyncio.gather(
                *(
                    self.call(
                        k,
                        tasks[k],
                        [
                            LLMMessage(role="system", content=system),
                            LLMMessage(role="user", content=payloads[tasks[k]]),
                        ],
                        schema,
                    )
                    for k in keys
                )
            )
            for k in keys:
                self.spent += cost(self.done[k], multiplier)
                tasks.pop(k)
            transient = [k for k in keys if self.done[k]["status"] in TEMPORARY]
            if transient and len(transient) < len(keys) / 2:
                if role in {"judge", "editor", "preliminary"}:
                    for k in transient:
                        uid = self.done[k]["id"]
                        if key(uid) == k:
                            raise Pause("Повторный отказ служебного запроса")
                        tasks[key(uid)] = uid
                    await asyncio.sleep(3)
            elif transient:
                raise Pause("Проверить отказ API")
            if any(
                self.done[k]["status"]
                not in {"ok", "ValidationError", "OutputParserException", *TEMPORARY}
                for k in keys
            ):
                raise Pause("Проверить отказ API")
        return {uid: self.done[key(uid)] for uid in payloads}
