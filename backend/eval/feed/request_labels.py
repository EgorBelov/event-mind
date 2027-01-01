"""Ответы Flash для поиска. Новые расходы только при --live."""
import argparse
import asyncio
import fcntl
import json
from typing import Any, cast

from eval.agent.world import FixedClock, World
from eval.feed.collect import DIR, ROOT, Meter, profiles
from eval.feed.compare import NOW
from eventmind.application.ports.llm import LLMGateway
from eventmind.application.search.use_cases import NlSearch

DATA = json.loads((ROOT / "requests.json").read_text())
PHRASES = [p[0] for p in profiles] + DATA["variants"]
QUERIES = PHRASES + [r[0] for r in DATA["constraints"]]
ANSWERS = ROOT / "request_answers.json"


async def extract(meter: Meter, i: int, queries: list[str] = QUERIES) -> dict[str, Any]:
    class Capture:
        async def structured_output(self, messages: Any, schema: Any, **kw: Any) -> Any:
            return await meter.call(str(i), messages, schema)

    search = NlSearch(cast(LLMGateway, Capture()), World([], now=NOW), FixedClock(NOW))
    result = await search._extract(queries[i])
    row = meter.history[str(i)]
    assert result.model_dump() == row["answer"]
    return {"phrase": queries[i], **row}


async def main(live: bool) -> None:
    path = DIR / "requests"
    path.mkdir(parents=True, exist_ok=True)
    with (path / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meter = Meter(live, directory=path)
        out = []
        for i in range(0, len(QUERIES), 4):
            out.extend(await asyncio.gather(*(
                extract(meter, j) for j in range(i, min(i + 4, len(QUERIES)))
            )))
        ANSWERS.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    asyncio.run(main(parser.parse_args().live))
