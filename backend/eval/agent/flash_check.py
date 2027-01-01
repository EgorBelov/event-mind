"""Ограниченная проверка первого шага. Без --live только чтение ответов."""

import asyncio
import hashlib
import json
import sys
import time
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from statistics import median
from typing import Any

import httpx

from eval.agent.toolcalls import DATA_PATH, _context, load_dataset, score_case
from eventmind.application.agent.prompts import build_system_prompt
from eventmind.application.agent.tools import ALL_TOOLS
from eventmind.application.ports.llm import LLMMessage
from eventmind.config import get_settings
from eventmind.infrastructure.llm.providers import create_llm_chain

OUTPUT = Path(__file__).with_name("flash_first.json")


async def balance() -> str:
    key = get_settings().deepseek_api_key.get_secret_value()
    async with httpx.AsyncClient(timeout=20) as client:
        response = await client.get(
            "https://api.deepseek.com/user/balance", headers={"Authorization": "Bearer " + key}
        )
        response.raise_for_status()
        return str(
            next(
                row["total_balance"]
                for row in response.json()["balance_infos"]
                if row["currency"] == "CNY"
            )
        )


async def main(live: bool) -> None:
    data = load_dataset()
    system = build_system_prompt(data.now, profile=data.profile, topics=data.topics)
    specs = [tool.spec() for tool in ALL_TOOLS]
    stamp = hashlib.sha256(
        DATA_PATH.read_bytes() + system.encode() + repr(specs).encode()
    ).hexdigest()
    report: dict[str, Any] = (
        json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {"stamp": stamp, "rows": {}}
    )
    rows = report["rows"]
    if live and len(rows) < len(data.cases):
        cfg = get_settings()
        if (
            cfg.llm_provider != "deepseek"
            or cfg.llm_model != "deepseek-v4-flash"
            or len(data.cases) != 38
            or report["stamp"] != stamp
        ):
            raise ValueError("Изменились условия проверки")
        current = await balance()
        print("CNY", current, flush=True)
        if Decimal(current) < 1:
            raise ValueError("Недостаточно средств")
        report.setdefault("before", current)
        chain = create_llm_chain(cfg)
        for case in data.cases:
            if case.id in rows:
                continue
            messages = [
                LLMMessage("system", system),
                *_context(data),
                LLMMessage("user", case.message),
            ]
            start = time.monotonic()
            try:
                step = await chain.complete_with_tools(
                    messages, specs, temperature=0, max_tokens=512
                )
                row = asdict(step)
            except Exception as exc:
                row = {"error": type(exc).__name__}
            row["ms"] = round(1000 * (time.monotonic() - start))
            rows[case.id] = row
            OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            if "error" in row:
                break
        report["after"] = await balance()
        OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    correct = strict = tokens = 0
    for case in data.cases:
        if case.id not in rows:
            continue
        row = rows[case.id]
        calls = row.get("tool_calls", [])
        call = calls[0] if calls else {}
        ok, passed, total = score_case(case, call.get("name"), call.get("arguments", {}))
        ok = ok and "error" not in row
        correct += ok
        strict += ok and passed == total
        tokens += sum(row.get("usage", {}).values())
        if not ok or passed != total or len(calls) > 1:
            print(case.id, row)
    if rows:
        print(
            len(rows),
            correct,
            strict,
            tokens,
            median(r["ms"] for r in rows.values()),
            report.get("after"),
        )


if __name__ == "__main__":
    asyncio.run(main("--live" in sys.argv))
