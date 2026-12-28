"""Два прохода на разработке, без доступа к резерву."""

import asyncio
import fcntl
import json

from eval.transfer.confirm import stability
from eval.transfer.iterate import measure
from eval.transfer.live import Row, cases
from eval.transfer.optimizer import control, locked
from eval.transfer.search_io import HOME, Journal


def details(rows: list[Row], runs: list[list[Row]]) -> Row:
    groups = {
        "all": rows,
        "public_ru": [r for r in rows if r["url"] and "ru" in r["groups"]],
        "public_en": [r for r in rows if r["url"] and "ru" not in r["groups"]],
    }
    result: Row = {"stability": stability(rows, runs)}
    for g, items in groups.items():
        ids = {r["id"] for r in items}
        result[g] = [
            measure(items, [a for a in run if a["id"].split("/")[0] in ids]) for run in runs
        ]
    return result


async def repeat(j: Journal, leader: str) -> None:
    spec = json.loads((HOME / f"{leader}.json").read_text())
    rows = cases("transfer") + cases("independent")
    base = [control("transfer", i) + control("independent", i) for i in [0, 1]]
    runs = [await j.run(leader, spec, rows, i) for i in [0, 1]]
    locked(HOME / f"{leader}-repeat.json", {"D2": details(rows, base), leader: details(rows, runs)})


if __name__ == "__main__":
    with (HOME / "calls.jsonl").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(repeat(Journal(), json.loads((HOME / "state.json").read_text())["leader"]))
