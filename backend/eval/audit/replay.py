"""Пересчёт на тех же аргументах без второго вызова модели."""

import asyncio
import json
import math
from pathlib import Path
from statistics import median
from typing import Any
from unittest.mock import Mock

from eval.agent.toolcalls import load_dataset, score_case
from eval.agent.world import FixedClock, World
from eval.audit.scenarios import BASE, NOW
from eventmind.application.search.schemas import SearchFilters
from eventmind.application.search.use_cases import NlSearch


async def replay() -> dict[str, Any]:
    rows = json.loads(Path(__file__).with_name("dialog.json").read_text())["runs"]
    queries = {r["query"]: r for r in rows if "query" in r}
    calls = {r["id"]: r for r in rows if "id" in r}
    results: dict[str, Any] = {}
    for kind in ("query", "id"):
        group = [r for r in rows if kind in r]
        times = sorted(r["seconds"] for r in group)
        results[kind] = {
            "attempts": len(group),
            "errors": sum(r["failed"] for r in group),
            "tokens": [sum(r["tokens"][i] or 0 for r in group) for i in [0, 1]],
            "median": median(times),
            "p95": times[math.ceil(0.95 * len(times)) - 1],
        }
    engine = NlSearch(Mock(), World([BASE], now=NOW), FixedClock(NOW))
    before = after = 0
    for r in queries.values():
        result = await engine.search_filters(SearchFilters(**r["filters"]))
        before += int(not r["failed"] and r["expected"] == r["found"])
        after += int(not r["failed"] and r["expected"] == [e.id for e in result.results])
    results["search"] = [len(queries), before, after]
    tool = strict = passed = total = 0
    errors = []
    for case in load_dataset().cases:
        row = calls[case.id]
        ok, n, k = score_case(case, row["got"], row["arguments"])
        if not row["failed"] and ok:
            tool += 1
            total += k
            passed += n
            if n == k:
                strict += 1
                continue
        errors.append(case.id)
    results["agent"] = {
        "cases": len(calls),
        "tool": tool,
        "strict": strict,
        "args": [passed, total],
        "misses": errors,
    }
    return results


if __name__ == "__main__":
    print(json.dumps(asyncio.run(replay()), indent=2))
