"""Явный сетевой шаг Q2. Модель не видит ожидаемые поля."""

import argparse
import asyncio
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

from langchain_core.callbacks import get_usage_metadata_callback

from eventmind.application.ingestion import normalizer
from eventmind.config import Settings
from eventmind.infrastructure.llm.providers import create_llm_chain

ROOT = Path(__file__).parent
CASES = ROOT / "cases.json"
CONTROL = normalizer._SYSTEM_PROMPT
TRIAL = CONTROL.replace(
    f"topics: {normalizer._PREFERRED_TOPICS}",
    f"topics: {normalizer._PREFERRED_TOPICS}, databases, qa, mobile, architecture, "
    "python, go, javascript, rust",
).replace(
    "topics — список slug'ов, минимум 1 для IT-событий.",
    """topics — только основные направления программы, обычно одно, при двух равноправных — оба.
СУБД, SQL, хранение → databases. Язык как тема или конференция языка → код языка.
Серверная разработка → backend, интерфейсы → frontend, тестирование → qa.
Язык или инструмент как средство работы — только в tech_stack. Не добавляй backend по умолчанию.""",
)
PAIRED = ("dev", "test")
SPLITS = (*PAIRED, "fresh", "confirm", "cross", "verify")
REPEAT = {
    "m138",
    "m4317",
    "m6232",
    "m4326",
    "h1",
    "h7",
    "h10",
    "h14",
    "u166",
    "u20011293",
    "u7431",
    "u2055",
    "w1",
    "w4",
    "w9",
    "w13",
    "v78",
    "v20010426",
    "v20011194",
    "z3342",
    "z2129",
    "b2",
    "b6",
    "b10",
    "b14",
    "b17",
    "p55",
    "n20010568",
    "x7409",
    "x8577",
    "c3",
    "c7",
    "c12",
    "c14",
    "pg0",
    "py2196",
    "d2",
    "d6",
    "f4711",
    "f5301",
    "t5",
    "t7",
}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def dataset(split: str) -> Path:
    return ROOT / f"{split}_cases.json" if split not in PAIRED else CASES


def schedule(split: str) -> list[tuple[str, str, int]]:
    rows = json.loads(dataset(split).read_text())[split]
    random.Random(217).shuffle(rows)
    calls: list[tuple[str, str, int]] = []
    for repeat in range(2):
        for i, row in enumerate(rows):
            if repeat and row["id"] not in REPEAT:
                continue
            arms = ["base"] if split not in PAIRED else ["base", "prompt"]
            if (i + repeat) % 2:
                arms.reverse()
            calls.extend((row["id"], arm, repeat) for arm in arms)
    return calls


async def run(split: str, dest: Path) -> None:
    settings = Settings()
    if settings.llm_provider != "gigachat" or not settings.gigachat_api_key.get_secret_value():
        raise ValueError("Для Q2 нужен GigaChat")
    chain = create_llm_chain(settings)
    service = normalizer.EventNormalizer(chain)
    prompts = {"base": CONTROL, "prompt": TRIAL}
    cases = {r["id"]: r for r in json.loads(dataset(split).read_text())[split]}
    meta = {
        "split": split,
        "model": settings.gigachat_model,
        "data": digest(dataset(split).read_text()),
        "prompts": {k: digest(v) for k, v in prompts.items()},
    }
    data: dict[str, Any] = {"meta": meta, "attempts": []}
    if dest.exists():
        data = json.loads(dest.read_text())
        if data["meta"] != meta:
            raise ValueError("Для новых данных нужен новый файл")
    for key, arm, repeat in schedule(split):
        row = cases[key]
        uid = f"{key}/{arm}/{repeat}"
        prior = [a for a in data["attempts"] if a["id"] == uid]
        if prior and prior[-1]["status"] == "ok":
            continue
        for _retry in range(len(prior), 2):
            start = perf_counter()
            status = "ok"
            answer = None
            with (
                get_usage_metadata_callback() as cb,
                # Обе инструкции измеряем на прежней постобработке v5.
                patch.object(normalizer, "apply_subject", lambda result, title, description: None),
                patch.object(normalizer, "_SYSTEM_PROMPT", prompts[arm]),
                patch.object(
                    normalizer, "PROMPT_VERSION", "normalizer-v5" if arm == "base" else "q2-topics"
                ),
            ):
                try:
                    value = await service.normalize(
                        title=row["title"],
                        raw_description=row["text"],
                        source_url=row["url"] or None,
                    )
                    answer = asdict(value)
                except Exception as exc:
                    status = type(exc.__cause__ or exc).__name__
            tokens = [
                sum(m["input_tokens"] for m in cb.usage_metadata.values()) or None,
                sum(m["output_tokens"] for m in cb.usage_metadata.values()) or None,
            ]
            elapsed = round(perf_counter() - start, 3)
            data["attempts"].append(
                {
                    "id": uid,
                    "status": status,
                    "seconds": elapsed,
                    "tokens": tokens,
                    "answer": answer,
                }
            )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")
            tmp.replace(dest)
            print(uid, status, elapsed, flush=True)
            if status == "ok":
                break
            if status in {"AuthenticationError", "PermissionDeniedError", "LLMUnavailable"}:
                raise RuntimeError("Доступ к модели отсутствует")
            await asyncio.sleep(65 if status == "RateLimitError" else 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    asyncio.run(run(args.split, args.output))
