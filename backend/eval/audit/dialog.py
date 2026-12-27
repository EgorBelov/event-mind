"""Живые проверки инструментов и поисковых фильтров на вымышленных репликах."""

import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback

from eval.agent.toolcalls import load_dataset, run_case
from eval.agent.world import FixedClock, World
from eval.audit.scenarios import BASE, NOW
from eventmind.application.search.use_cases import NlSearch
from eventmind.config import Settings
from eventmind.infrastructure.llm.providers import create_llm_chain

REQUESTS = [
    ("Покажи очные встречи в Москве", [1]),
    ("Что есть 2 марта 2030 года в Москве?", [1]),
    ("Только онлайн", []),
    ("Есть митапы в Казани?", []),
    ("Нужны конференции в Москве", []),
    ("Покажи мероприятия на 4 марта 2030 года", []),
]


async def collect(output: Path) -> None:
    settings = Settings()
    if settings.llm_provider != "gigachat" or not settings.gigachat_api_key.get_secret_value():
        raise ValueError("Нужен GigaChat")
    chain = create_llm_chain(settings)
    dataset = load_dataset()
    search = NlSearch(chain, World([BASE], now=NOW), FixedClock(NOW))
    report: dict[str, Any] = {"model": settings.gigachat_model, "runs": []}
    if output.exists():
        raise ValueError("Используйте новый файл")
    for idx in range(len(dataset.cases) + len(REQUESTS)):
        for retry in range(2):
            start = time.perf_counter()
            with get_usage_metadata_callback() as cb:
                if idx < len(REQUESTS):
                    question, expected = REQUESTS[idx]
                    result = await search.execute(question)
                    row: dict[str, Any] = {
                        "query": question,
                        "filters": result.filters,
                        "expected": expected,
                        "found": [e.id for e in result.results],
                    }
                    failure = not cb.usage_metadata
                else:
                    case = dataset.cases[idx - len(REQUESTS)]
                    response = await run_case(chain, dataset, case)
                    failure = response.error is not None
                    response.error = "unavailable" if failure else None
                    row = asdict(response)
            row.update(
                seconds=round(time.perf_counter() - start, 3),
                retry=retry,
                failed=failure,
                tokens=[
                    sum(
                        (m["input_tokens"] if k == "input_tokens" else m["output_tokens"])
                        for m in cb.usage_metadata.values()
                    )
                    or None
                    for k in ("input_tokens", "output_tokens")
                ],
            )
            report["runs"].append(row)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            print(idx, failure, flush=True)
            if not failure or retry:
                break
            await asyncio.sleep(65)


if __name__ == "__main__":
    asyncio.run(collect(Path(sys.argv[1])))
