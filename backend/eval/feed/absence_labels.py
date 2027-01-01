"""Слепая оценка и фильтры без передачи выдачи или эталонов."""

import argparse
import asyncio
import fcntl
import json

from eval.feed.collect import DIR, ROOT, Meter, inputs, judge
from eval.feed.request_labels import extract

QUESTIONS = json.loads((ROOT / "absence.json").read_text())
LABELS = ROOT / "absence_labels.json"


async def main(live: bool) -> None:
    path = DIR / "absence"
    path.mkdir(parents=True, exist_ok=True)
    with (path / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meter = Meter(live, directory=path)
        tasks = [[q, []] for q in QUESTIONS]
        answers = []
        for start in range(0, len(tasks), 4):
            answers.extend(
                await asyncio.gather(
                    *(
                        extract(meter, j, QUESTIONS)
                        for j in range(start, min(start + 4, len(tasks)))
                    )
                )
            )
        votes = []
        cards = inputs()
        for start in range(0, len(cards), 5):
            votes.extend(
                await asyncio.gather(
                    *(judge(meter, j, cards[j], tasks=tasks) for j in range(start, start + 5))
                )
            )
            print(len(votes), len(meter.history), meter.used, flush=True)
        usage = [
            {k: row[k] for k in ("id", "sig", "tokens", "seconds", "micro")}
            for key, row in sorted(meter.history.items())
            if key.startswith("judge/")
        ]
        LABELS.write_text(
            json.dumps(
                {"filters": answers, "votes": votes, "usage": usage},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    asyncio.run(main(parser.parse_args().live))
