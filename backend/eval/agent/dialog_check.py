"""Шесть задач на приложении в памяти. Без --live только воспроизведение."""

import asyncio
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from eval.agent.flash_check import balance
from eval.agent.world import USER_ID, QueryEmbedding, World, build_stack
from eval.feed.boundaries import BASE
from eval.feed.compare import NOW
from eventmind.application.agent.config import AgentConfig
from eventmind.application.ports.llm import (
    LLMMessage,
    LLMUnavailable,
    LLMUsage,
    ToolCall,
    ToolSpec,
    ToolStep,
)
from eventmind.config import get_settings
from eventmind.infrastructure.llm.providers import create_llm_chain

PATH = Path(__file__).with_name("dialogs_v3.json")
CASES = [
    ("Анализ данных в продукте", "data_science", "middle", "Разберут отчёты о продажах."),
    ("Приложения для смартфонов", "mobile", "any", "Обсудят выпуск приложений."),
    ("Тестирование сервисов", "testing", "beginner",
     "Вводное занятие. Для практики нужно уметь отправлять запросы к серверу."),
]
TASKS = [
    ("Найди онлайн-лекцию по анализу данных", "Сохрани её"),
    ("Есть очная конференция в Омске?",),
    ("Смени мой город на Казань", "Нет"),
    ("Предпочитаю только онлайн, поменяй формат", "Да"),
    ("Добавь к моим интересам мобильную разработку", "Да"),
    ("Напомни мой опыт, интересы и город из профиля",),
]


class Tape:
    def __init__(self, live: bool, path: Path) -> None:
        self.path = path
        self.live = live
        self.data: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {"calls": []}
        self.reuse = {}
        if path == PATH:
            previous = json.loads(PATH.with_name("dialogs_v2.json").read_text())
            self.reuse = {row["key"]: row for row in previous["calls"]}
        self.index = 0
        self.chain = create_llm_chain(get_settings())
        self.started = False

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + "\n")

    async def complete_with_tools(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolSpec],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ToolStep:
        calls = self.data["calls"]
        key = hashlib.sha256(repr((messages, tools, temperature)).encode()).hexdigest()
        if self.index == len(calls) and self.live and key in self.reuse:
            calls.append(dict(self.reuse[key], reused=True))
            self.save()
        if self.index == len(calls):
            if self.path == PATH and sum(not row.get("reused") for row in calls) >= 3:
                raise LLMUnavailable("Лимит дополнительных вызовов")
            if not self.live or self.index >= 18 or "after" in self.data:
                raise LLMUnavailable("Нет записи")
            if not self.started:
                cfg = get_settings()
                if cfg.llm_provider != "deepseek" or cfg.llm_model != "deepseek-v4-flash":
                    raise ValueError("Нужен Flash")
                current = await balance()
                if Decimal(current) < 1:
                    raise ValueError("Недостаточно средств")
                self.data.setdefault("before", current)
                self.started = True
            start = time.monotonic()
            try:
                step = await self.chain.complete_with_tools(
                    messages, tools, temperature=temperature, max_tokens=512
                )
                item = asdict(step)
            except Exception as exc:
                item = {"error": type(exc).__name__}
                self.live = False
            calls.append({"key": key, "ms": round((time.monotonic() - start) * 1000), "step": item})
            self.save()
        row = calls[self.index]
        if row["key"] != key:
            raise ValueError("Изменился вход")
        self.index += 1
        raw = row["step"]
        if "error" in raw:
            raise LLMUnavailable(raw["error"])
        return ToolStep(
            raw["text"],
            tuple(ToolCall(**c) for c in raw["tool_calls"]),
            raw["provider"],
            LLMUsage(**raw["usage"]),
        )


async def encode(text: str) -> list[float]:
    return [1.0]


async def run(
    live: bool = False, *, levels: bool = False, path: Path | None = None,
) -> list[list[dict[str, Any]]]:
    tape = Tape(live, path or (PATH.with_name("levels.json") if levels else PATH))
    gateway = create_llm_chain(get_settings())
    gateway.set_links([])
    event = replace(
        BASE,
        title="Анализ данных в продукте",
        topics=["data_science"],
        date=BASE.start_at.date().isoformat() if BASE.start_at else "",
    )
    other = replace(
        event,
        id=2,
        title="Приложения для смартфонов",
        topics=["mobile"],
        format="offline",
        city="perm",
    )
    results = []
    tasks = TASKS
    if levels:
        tasks = [
            (f"Почему мне подходит лекция «{title}» (номер 1)? Мне будет сложно?",)
            for title, *_ in CASES
        ]
    for index, task in enumerate(tasks):
        events = [event, other]
        if levels:
            title, topic, level, description = CASES[index]
            events = [replace(event, title=title, topics=[topic], level=level,
                              description=description)]
        world = World(events, now=NOW)
        user = world.user
        user.city = "moscow"
        user.profile.interests = ["data_science"]
        user.profile.level = "middle"
        stack = build_stack(
            world,
            agent_llm=tape,
            gateway=gateway,
            embedding=QueryEmbedding(encode, 1),
            config=AgentConfig(max_steps=3),
        )
        turns = []
        for message in task:
            reply = await stack.agent.execute(USER_ID, message, channel="eval")
            turns.append(
                {
                    "message": message,
                    "text": reply.text,
                    "stop": reply.stop_reason,
                    "events": [e.id for e in reply.events],
                    "city": user.city,
                    "format": user.preferred_format,
                    "interests": list(user.profile.interests),
                    "actions": list(user.interactions),
                }
            )
        results.append(turns)
    if tape.started:
        tape.data["after"] = await balance()
        tape.data["results"] = results
        tape.save()
    assert tape.index == len(tape.data["calls"])
    return results


if __name__ == "__main__":
    result = asyncio.run(run("--live" in sys.argv, levels="--levels" in sys.argv))
    print(json.dumps(result, ensure_ascii=False))
