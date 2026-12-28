"""Журнал вызовов эксперимента. Запись намерения на диск предшествует отправке."""

import asyncio
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel, Field, create_model

from eval.transfer.live import DEEPSEEK, ROOT, Row, SupportedEvent, messages
from eventmind.application.ports.llm import LLMMessage
from eventmind.config import Settings
from eventmind.infrastructure.llm.providers import create_llm_chain

HOME = ROOT / "search"


class Link(BaseModel):
    outcome: str = Field(
        description="Самостоятельный результат обучения, к которому относится тема"
    )
    quote: str = Field(description="Дословный фрагмент о результате")
    code: str = Field(description="Код предмета этого результата в snake_case")


class Plan(BaseModel):
    goal: str = Field(description="Главная цель всей встречи")
    outcomes: list[str] = Field(description="Самостоятельные результаты обучения")
    tech_stack: list[str] = Field(description="Явно названные технологии и инструменты")
    topics: list[Link] = Field(description="Для каждой темы укажи результат и подтверждение")


class Compact(BaseModel):
    goal: str = Field(description="Главная цель всей встречи")
    tech_stack: list[str] = Field(description="Явно названные технологии и инструменты")
    topics: list[Link] = Field(description="Для каждой темы укажи результат и подтверждение")


def schema(base: type[BaseModel]) -> type[BaseModel]:
    fields: dict[str, Any] = {
        k: (f.annotation, f)
        for k, f in SupportedEvent.model_fields.items()
        if k not in ("topics", "topic_evidence", "tech_stack")
    }
    return create_model("StructuredEvent", __base__=base, **fields)


SCHEMAS: dict[str, type[BaseModel]] = {"D2": SupportedEvent, "plan": schema(Plan), "compact": schema(Compact)}


def flatten(record: Row) -> Row:
    a = record["answer"]
    if not a or "goal" not in a:
        return record
    return {
        **record,
        "answer": {
            **{k: v for k, v in a.items() if k in SupportedEvent.model_fields},
            "topics": [x["code"] for x in a["topics"]],
            "topic_evidence": [x["quote"] for x in a["topics"]],
        },
    }


def append(path: Path, row: Row) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


class Pause(Exception):
    pass


class Journal:
    def __init__(self, limit: int, home: Path = HOME) -> None:
        self.limit = limit
        self.path = home / "calls.jsonl"
        self.done: dict[str, Row] = {}
        self.count = 0
        self.settings = Settings()
        self.chain = create_llm_chain(self.settings)
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                item = json.loads(line)
                if "status" in item:
                    self.done[item["key"]] = item
                else:
                    self.count += 1
        if self.count != len(self.done):
            raise Pause("Неизвестный исход отправки, требуется сверка журнала")

    async def call(self, key: str, uid: str, msg: list[LLMMessage], model: type[Any]) -> None:
        if key in self.done:
            return
        if self.count >= self.limit:
            raise Pause("Лимит запросов")
        s = self.settings
        if (
            s.llm_provider != "deepseek"
            or s.llm_model != DEEPSEEK
            or not s.deepseek_api_key.get_secret_value()
        ):
            raise Pause("Нужен DeepSeek V4 Flash")
        append(self.path, {"key": key, "provider": s.llm_identity})
        self.count += 1
        start = perf_counter()
        status = "ok"
        answer = None
        with get_usage_metadata_callback() as cb:
            try:
                res = await self.chain.structured_output_result(msg, model, temperature=0.0)
                if res.provider != s.llm_identity:
                    raise ValueError()
                answer = res.value.model_dump()
            except Exception as exc:
                status = type(exc.__cause__ or exc).__name__
        tokens = [
            sum(v["input_tokens"] for v in cb.usage_metadata.values()) or None,
            sum(v["output_tokens"] for v in cb.usage_metadata.values()) or None,
        ]
        item = {
            "key": key,
            "id": uid,
            "answer": answer,
            "status": status,
            "tokens": tokens,
            "seconds": round(perf_counter() - start, 3),
        }
        append(self.path, item)
        self.done[key] = item
        print(self.count, key, status, flush=True)

    async def run(self, name: str, spec: Row, rows: list[Row], repeat: int = 0) -> list[Row]:
        plan = {f"{name}/{repeat}/{r['id']}": r for r in rows}
        todo = [k for k in plan if k not in self.done]
        while todo:
            keys = todo[: max(0, min(4, self.limit - self.count))]
            if not keys:
                raise Pause(f"Лимит запросов. Для конца {name} ещё {len(todo)}")
            await asyncio.gather(
                *(
                    self.call(
                        k,
                        plan[k]["id"],
                        [
                            LLMMessage(role="system", content=spec["prompt"]),
                            messages(plan[k], "trial", "D2")[1],
                        ],
                        SCHEMAS[spec["shape"]],
                    )
                    for k in keys
                )
            )
            if any(
                self.done[k]["status"]
                in {
                    "PermissionDeniedError",
                    "AuthenticationError",
                    "RateLimitError",
                    "LLMUnavailable",
                }
                for k in keys
            ):
                raise Pause("Провайдер недоступен")
            todo = todo[len(keys) :]
        return [flatten(self.done[k]) for k in plan]
