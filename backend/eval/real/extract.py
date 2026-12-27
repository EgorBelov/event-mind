"""Явный платный шаг пилота. Внешней модели доступны только публичные тексты и тестовые запросы."""
from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

from eval.real.highload import Study, fingerprint
from eventmind.application.ingestion.normalizer import PROMPT_VERSION, EventNormalizer
from eventmind.application.recommender.profile_extractor import ProfileExtractor
from eventmind.config import Settings
from eventmind.infrastructure.llm.providers import create_llm_chain


# Из общего заголовка программы. Секция и имена докладчиков сюда не попадают.
def context(study: Study) -> str:
    return f"Доклад из программы конференции HighLoad++ {study.year} в Москве."


def signature(study: Study) -> str:
    inputs = {
        "events": [(e.id, fingerprint(e)) for e in study.events],
        "profiles": [(p.id, p.about) for p in study.personas],
        "prompt": PROMPT_VERSION,
        "profile": 1,
        "context": context(study),
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


async def extract(study: Study, path: Path) -> None:
    settings = Settings()
    if settings.llm_provider != "gigachat" or not settings.gigachat_api_key.get_secret_value():
        raise ValueError("Для пилота нужны GigaChat и ключ доступа")
    meta = {"signature": signature(study), "model": settings.gigachat_model}
    data: dict[str, Any] = {"meta": meta, "events": {}, "profiles": {}, "attempts": []}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["meta"] != meta:
            raise ValueError("Входные данные или модель изменились. Укажите новый файл.")
    chain = create_llm_chain(settings)
    normalizer = EventNormalizer(chain)
    extractor = ProfileExtractor(chain)

    def save(group: str, key: str, status: str) -> None:
        data["attempts"].append([group, key, status])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        print(group, key, status, flush=True)

    async def collect(
        group: str, key: str, request: Callable[[], Awaitable[dict[str, Any]]]
    ) -> None:
        if key in data[group]:
            return
        # Дважды не разобранная структура даёт пустые признаки. Доклад остаётся
        # в сравнении, чтобы все методы оценивались на том же каталоге.
        def use_missing() -> bool:
            invalid = sum(
                1 for kind, uid, status in data["attempts"]
                if kind == group and uid == key and status in {"KeyError", "ValueError"}
            )
            if group != "events" or invalid < 2:
                return False
            data[group][key] = {}
            save(group, key, "missing")
            return True

        if use_missing():
            return
        for attempt in range(2):
            try:
                data[group][key] = await request()
            except Exception as exc:
                cause = type(exc.__cause__ or exc).__name__
                save(group, key, cause)
                if use_missing():
                    return
                if attempt or not exc.__cause__:
                    raise RuntimeError(
                        "Извлечение остановлено. Сохранены успешные результаты и тип ошибки."
                    ) from None
                await asyncio.sleep(65 if cause == "RateLimitError" else 3)
            else:
                save(group, key, "ok")
                return

    async def event_at(index: int) -> dict[str, Any]:
        event = study.events[index]
        result = await normalizer.normalize(
            title=event.title, raw_description=f"{context(study)}\n{event.description}",
            source_url=None,
        )
        return {
            "topics": result.topics, "tech_stack": result.tech_stack,
            "quality_score": result.quality_score, "hype_score": result.hype_score,
        }

    for i, event in enumerate(study.events):
        await collect("events", str(event.id), partial(event_at, i))
    vocabulary = sorted({t for item in data["events"].values() for t in item.get("topics", [])})

    async def profile_for(about: str) -> dict[str, Any]:
        return asdict(await extractor.extract(about, known_topics=vocabulary))

    for persona in study.personas:
        await collect("profiles", persona.id, partial(profile_for, persona.about))
