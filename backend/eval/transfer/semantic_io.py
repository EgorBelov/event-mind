"""Возобновляемые запросы Q2I. Деньги считаем в миллионных долях юаня."""

import asyncio
import json
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any

from pydantic import BaseModel

from eval.transfer.live import DEEPSEEK, ROOT, Row
from eval.transfer.search_io import Journal, Pause, append
from eventmind.application.ports.llm import LLMMessage

DIR = ROOT / "semantic"
# 25 минус резерв при остановке search на вызове 5815, округлено вниз.
CAP = 4_550_000
HOLD = 60_000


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
    def __init__(self) -> None:
        super().__init__(home=DIR)
        requests = DIR / "requests.jsonl"
        prices = (
            {
                a["key"]: a.get("multiplier", 1 if i < 417 else 2)
                for i, a in enumerate(map(json.loads, requests.read_text().splitlines()))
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

    async def allow(self) -> None:
        if (DIR / ".pause").exists() or self.spent + HOLD > CAP:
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
            return f"{role}/{repeat}/{uid}/" + digest([signature, payloads[uid]])

        tasks = {key(uid): uid for uid in payloads if key(uid) not in self.done}
        while tasks:
            await self.allow()
            keys = list(tasks)[: min(20, (CAP - self.spent) // HOLD)]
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
                    DIR / "requests.jsonl",
                    {
                        "key": k,
                        **signature,
                        "user": payloads[uid],
                        "utc": now.isoformat(),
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
            if any(
                self.done[k]["status"] not in ("ok", "ValidationError", "OutputParserException")
                for k in keys
            ):
                raise Pause("Проверить отказ API")
        return {uid: self.done[key(uid)] for uid in payloads}
