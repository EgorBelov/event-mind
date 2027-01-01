"""Отдельный журнал слепой разметки обычных профилей. По умолчанию без сети."""
import argparse
import asyncio
import fcntl
import json
from typing import Any

from eval.feed.collect import DIR, ROOT, Meter, inputs, judge

CASES = json.loads((ROOT / "regular.json").read_text())
LABELS = ROOT / "regular_votes.json"


async def collect(live: bool, *, pivot: bool = False) -> None:
    name = "pivot" if pivot else "regular"
    cases = json.loads((ROOT / f"{name}.json").read_text())
    tasks = [
        [f"{role}, {level}. {', '.join(stack)}. {goal}", []]
        for role, level, stack, _, _, goal, *_ in cases
    ]
    path = DIR / name
    path.mkdir(exist_ok=True, parents=True)
    with (path / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meter = Meter(live, directory=path)
        out: list[dict[str, Any]] = []
        cards = inputs()[:40] if pivot else inputs()
        for start in range(0, len(cards), 5):
            out.extend(await asyncio.gather(*(
                judge(meter, i, cards[i], tasks=tasks) for i in range(start, start + 5)
            )))
            print(len(out), len(meter.history), meter.used, flush=True)
        usage = [
            {k: row[k] for k in ("id", "sig", "tokens", "seconds", "micro")}
            for _, row in sorted(meter.history.items())
        ]
        (ROOT / f"{name}_usage.json").write_text(json.dumps(usage, indent=1) + "\n")
        (ROOT / f"{name}_votes.json").write_text(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--pivot", action="store_true")
    args = parser.parse_args()
    asyncio.run(collect(args.live, pivot=args.pivot))
