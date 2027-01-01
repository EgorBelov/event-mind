"""Слепые оценки для проверки смены интересов. Платный режим только по --live."""
import argparse
import asyncio
import fcntl
import json

from eval.audit.data import HOME
from eval.feed.collect import DIR, ROOT, Meter, judge
from eval.feed.extract import extract

CASES = json.loads((ROOT / "switch.json").read_text())
PATH = DIR / "switch"
LABELS = ROOT / "switch_votes.json"


def cards() -> list[dict[str, str]]:
    rows = json.loads((HOME / "development.json").read_text())[50:98]
    assert len({r["id"] for r in rows}) == 48
    return [{"title": r["title"], "text": r["text"]} for r in rows]


async def collect(live: bool) -> None:
    tasks = [[f"{role}, {level}. {goal}", []] for role, level, _, _, _, goal in CASES]
    PATH.mkdir(exist_ok=True, parents=True)
    with (PATH / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meter = Meter(live, directory=PATH)
        rows = cards()
        votes = []
        for start in range(0, len(rows), 4):
            batch = range(start, start + 4)
            votes.extend(await asyncio.gather(*(
                judge(meter, i, rows[i], tasks=tasks) for i in batch
            )))
            await asyncio.gather(*(extract(meter, i, rows[i]) for i in batch))
            print(len(votes), len(meter.history), meter.used, flush=True)
        usage = [
            {k: row[k] for k in ("id", "sig", "tokens", "seconds", "micro")}
            for _, row in sorted(meter.history.items())
        ]
        (ROOT / "switch_usage.json").write_text(json.dumps(usage, indent=1) + "\n")
        LABELS.write_text(json.dumps(votes, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    asyncio.run(collect(parser.parse_args().live))
