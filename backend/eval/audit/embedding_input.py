"""Сверка первого текста для вектора и пересчёта по сохранённой карточке."""

import asyncio
import json
from datetime import datetime
from unittest.mock import AsyncMock, Mock

from eval.audit.collect import CASES
from eventmind.application.ingestion.config import IngestionConfig
from eventmind.application.ingestion.normalizer import NormalizedResult
from eventmind.application.ingestion.use_cases import (
    NormalizeRawEvents,
    NormalizeResult,
    event_embedding_text,
)
from eventmind.domain.events.entities import RawEvent


async def check() -> dict[str, list[str]]:
    failures = {"raw": [], "summary": [], "both": []}  # type: dict[str, list[str]]
    cases = json.loads(CASES.read_text())
    for split, rows in cases.items():
        answers = json.loads(CASES.with_name(f"{split}.json").read_text())["answers"]
        for key, title, raw, url, _ in rows["events"]:
            answer = answers[key]
            if not answer["is_event"]:
                continue
            for field in ("start_at", "end_at"):
                if answer[field]:
                    answer[field] = datetime.fromisoformat(answer[field])
            for cfg in (
                IngestionConfig(),
                IngestionConfig(embedding_text_mode="summary"),
                IngestionConfig(embedding_text_mode="both"),
            ):
                normalizer = Mock(normalize=AsyncMock(return_value=NormalizedResult(**answer)))
                encoder = Mock(embed_text=AsyncMock(return_value=[1.0]))
                uow = Mock(
                    topics=Mock(ensure_codes=AsyncMock(return_value={})),
                    raw_events=Mock(update=AsyncMock()),
                    events=Mock(
                        add=AsyncMock(),
                        exists_by_source_url=AsyncMock(return_value=False),
                        find_similar=AsyncMock(return_value=[]),
                    ),
                )
                pipeline = NormalizeRawEvents(Mock(), normalizer, encoder, cfg)
                await pipeline._process_one(
                    uow, RawEvent("control", title, raw, url), NormalizeResult()
                )
                event = uow.events.add.await_args.args[0]
                first = encoder.embed_text.await_args.args[0]
                second = event_embedding_text(
                    event.title, event.description, event.summary, mode=cfg.embedding_text_mode
                )
                if first != second or not first:
                    failures[cfg.embedding_text_mode].append(key)
    return failures


if __name__ == "__main__":
    print(json.dumps(asyncio.run(check())))
