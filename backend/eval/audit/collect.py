"""Явный сетевой шаг Q1. Только закреплённые открытые и вымышленные входы."""

import argparse
import asyncio
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

from langchain_core.callbacks import get_usage_metadata_callback

from eventmind.application.ingestion.normalizer import EventNormalizer
from eventmind.application.recommender import profile_extractor as profile
from eventmind.config import Settings
from eventmind.infrastructure.llm.providers import create_llm_chain

CASES = Path(__file__).with_name("cases.json")
VOCAB = "databases python go docker kubernetes react pytorch wireshark sql".split()


EXTRA = (
    "\nВ interests включай также названные технологии, которые человек хочет изучить, "
    "если они есть в каталоге. Опыт работы сам по себе не означает интерес."
)


async def collect(split: str, dest: Path, experiment: bool) -> None:
    settings = Settings()
    if settings.llm_provider != "gigachat" or not settings.gigachat_api_key.get_secret_value():
        raise ValueError("Для Q1 нужен GigaChat")
    cases = json.loads(CASES.read_text())[split]
    meta = {
        "split": split,
        "model": settings.gigachat_model,
        "sha256": hashlib.sha256(CASES.read_bytes()).hexdigest(),
    }
    if experiment:
        meta["variant"] = "goal_topics"
        cases = {"profiles": cases["profiles"]}
    data: dict[str, Any] = {"meta": meta, "attempts": [], "answers": {}}
    if dest.exists():
        data = json.loads(dest.read_text())
        if data["meta"] != meta:
            raise ValueError("Данные изменились")
    chain = create_llm_chain(settings)
    events = EventNormalizer(chain)
    profiles = profile.ProfileExtractor(chain)
    for group, rows in cases.items():
        for key, text, other, url, *_ in rows:
            if key in data["answers"]:
                continue
            for retry in range(2):
                start = perf_counter()
                status = "ok"
                with get_usage_metadata_callback() as cb:
                    try:
                        if group == "events":
                            answer = asdict(
                                await events.normalize(
                                    title=text,
                                    raw_description=other,
                                    source_url=url or None,
                                )
                            )
                        else:
                            prompt = profile._SYSTEM_PROMPT + (EXTRA if experiment else "")
                            with patch.object(profile, "_SYSTEM_PROMPT", prompt):
                                entry = await profiles.extract(text, known_topics=VOCAB)
                            answer = asdict(entry)
                        data["answers"][key] = answer
                    except Exception as exc:
                        status = type(exc.__cause__ or exc).__name__
                tokens = [
                    sum(
                        (u["input_tokens"] if field == "input_tokens" else u["output_tokens"])
                        for u in cb.usage_metadata.values()
                    )
                    or None
                    for field in ("input_tokens", "output_tokens")
                ]
                attempt = [key, status, round(perf_counter() - start, 3), *tokens]
                data["attempts"].append(attempt)
                if retry and status != "ok":
                    data["answers"][key] = {}
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str))
                tmp.replace(dest)
                print(attempt, flush=True)
                if status == "ok" or retry:
                    break
                await asyncio.sleep(65 if status == "RateLimitError" else 5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--experiment", action="store_true")
    args = parser.parse_args()
    asyncio.run(collect(args.split, args.output, args.experiment))
