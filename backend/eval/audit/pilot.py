"""One fixed paired comparison. No access to external labels or holdout."""

import argparse
import asyncio
import fcntl
import json

from eval.audit.data import HOME, digest, save
from eval.transfer.architectures import compute
from eval.transfer.semantic_io import DIR, Session
from eval.transfer.semantic_loop import load

EXPECTED = "6a747b467008943a2676c97f19ac8641aad4f01bf4c3e9a556c17d1e1293c2c9"


class Replay(Session):
    def __init__(self) -> None:
        from eval.transfer.semantic_report import ledger

        stats = ledger(HOME)
        if stats["pending"]:
            raise ValueError("Неполный журнал")
        self.count = stats["calls"]
        self.spent = stats["upper_micro_cny"]
        self.done = {
            v["key"]: v
            for v in map(json.loads, (HOME / "calls.jsonl").read_text().splitlines())
            if "status" in v
        }

    async def allow(self) -> None:
        raise RuntimeError("Нет записи. Платная отправка отключена")


async def run(*, live: bool = False) -> None:
    data = (HOME / "pilot.json").read_text()
    if digest(data) != EXPECTED:
        raise ValueError("Pilot drift")
    rows = [
        {**r, "url": "", "topics": [], "date": None, "format": None, "tech": []}
        for r in json.loads(data)
    ]
    j = Session(HOME) if live else Replay()
    j.cap = 1_000_000
    j.limit = 260
    for line in (DIR / "calls.jsonl").open():
        if line.startswith('{"key": "guide/') and "status" in line:
            record = json.loads(line)
            j.done[record["key"]] = record
    for n in range(2):
        for name in ["a0036", "a0058"]:
            j.version = f"audit-{name}"
            result = await compute(j, rows, load(DIR / (name + ".json")), n)
            save(HOME / f"{name}-{n}.json", result["pred"])
    print(j.count, j.spent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    with (HOME / "calls.jsonl").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(live=args.live))
