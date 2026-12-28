"""Журнал вызовов эксперимента. Запись намерения на диск предшествует отправке."""

import asyncio
import json
import os
from itertools import pairwise
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx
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


SCHEMAS: dict[str, type[BaseModel]] = {
    "D2": SupportedEvent,
    "plan": schema(Plan),
    "compact": schema(Compact),
}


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


def ceiling(runs: list[Row]) -> float:
    """Резерв по цене без кеша в часы пик. Неизвестный расход учитываем отдельно."""
    return (
        sum((2 * a["tokens"][0] + 8 * a["tokens"][1]) if all(a["tokens"]) else 40000 for a in runs)
        / 1_000_000
    )


class Subject(BaseModel):
    subject: str = Field(description="Конкретный предмет самостоятельного разбора")
    discipline: str = Field(description="Общая дисциплина этого предмета для каталога")


class Lesson(BaseModel):
    quote: str = Field(description="Фрагмент программы, обосновывающий самостоятельный результат")
    outcome: str = Field(description="Чему посвящена эта часть по существу")
    discipline: str = Field(description="Дисциплина для этого результата без частных деталей")


class Scope(BaseModel):
    content: str = Field(description="What question does the session address?")
    field: str = Field(description="Which professional discipline studies that question?")


SCALES: dict[str, Any] = {"subject": list[Subject], "lesson": list[Lesson], "scope": list[Scope]}


def response_type(spec: Row) -> type[BaseModel]:
    base = SCHEMAS[spec["shape"]]
    if "analysis_field" not in spec and "order" not in spec and "scale" not in spec:
        return base
    fields: dict[str, Any] = {}
    if "analysis_field" in spec:
        fields["interpretation"] = (str, Field(description=spec["analysis_field"]))
    fields.update({k: (f.annotation, f) for k, f in base.model_fields.items()})
    if "order" in spec:
        front = spec["order"]
        fields = {**{k: fields[k] for k in front if k in fields}, **fields}
    if "scale" in spec:
        level = SCALES[spec["scale"]]
        scale = (
            level,
            Field(
                description="Для каждого самостоятельного результата отдели конкретное "
                "содержание от области. В topics укажи коды областей."
            ),
        )
        ordered = {}
        for k, v in fields.items():
            if k == "topics":
                ordered["subjects"] = scale
            ordered[k] = v
        fields = ordered
    return create_model("InterpretedEvent", **fields)


def reserved(history: list[Row], runs: list[Row]) -> float:
    """Списания плюс резерв без кеша с запасом на задержку четырёх обновлений."""
    debits = [b["count"] for a, b in pairwise(history) if b["delta"] > a["delta"]]
    if len(debits) < 5:
        return max(float(history[-1]["charged"]), ceiling(runs))
    return float(history[-1]["charged"]) + ceiling(runs[debits[-5] :])


class Journal:
    def __init__(self, limit: int | None = None, home: Path = HOME) -> None:
        self.limit = limit
        self.width = 28 if limit is None else 4
        self.until = 0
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

    async def allow(self) -> None:
        if (self.path.parent / ".pause").exists():
            raise Pause("Контрольная точка")
        if self.count < self.until:
            return
        key = self.settings.deepseek_api_key.get_secret_value()
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(
                "https://api.deepseek.com/user/balance", headers={"Authorization": "Bearer " + key}
            )
            response.raise_for_status()
            remaining = float(
                next(
                    x["total_balance"]
                    for x in response.json()["balance_infos"]
                    if x["currency"] == "CNY"
                )
            )
        path = self.path.with_name("cost.jsonl")
        # Дельты вместо записи персонального баланса.
        reference = float(os.environ["Q2I_REFERENCE_CNY"])
        delta = round(reference - remaining, 4)
        old = (
            json.loads(path.read_text().splitlines()[-1])
            if path.exists()
            else {"delta": 0, "charged": 0.50}
        )
        charged = round(old["charged"] + max(0, delta - old["delta"]), 4)
        if old.get("count") != self.count or delta != old["delta"]:
            append(path, {"delta": delta, "charged": charged, "count": self.count})
        history = [json.loads(line) for line in path.read_text().splitlines()]
        room = min(25 - reserved(history, list(self.done.values())), remaining)
        if room <= 0.10:
            raise Pause("Остаток бюджета меньше резерва для безопасной отправки")
        self.width = min(28, max(1, int((room - 0.06) / 0.04)))
        self.until = self.count + self.width

    async def call(self, key: str, uid: str, msg: list[LLMMessage], model: type[Any]) -> None:
        if key in self.done:
            return
        await self.allow()
        if self.limit is not None and self.count >= self.limit:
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
            await self.allow()
            capacity = (
                self.until - self.count
                if self.limit is None
                else min(self.until, self.limit) - self.count
            )
            keys = todo[: max(0, min(self.width, capacity))]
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
                        response_type(spec),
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
