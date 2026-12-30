from typing import Any, cast

from eval.feed.collect import Meter
from eventmind.application.ingestion.normalizer import EventNormalizer
from eventmind.application.ports.llm import LLMGateway, StructuredResult


async def extract(m: Meter, i: int, row: dict[str, str]) -> dict[str, Any]:
    class Capture:
        async def structured_output_result(self, msg: Any, schema: Any, **kw: Any) -> Any:
            value = await m.call(f"event/{i}", msg, schema)
            return StructuredResult(value, "deepseek:deepseek-v4-flash")

    result = await EventNormalizer(cast(LLMGateway, Capture()), semantic=True).normalize(
        title=row["title"], raw_description=row["text"], source_url=None
    )
    from dataclasses import asdict

    return {**asdict(result), "subjects": [s.model_dump() for s in result.subjects]}
