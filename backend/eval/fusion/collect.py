"""One capped Flash series. The blind reviewers never receive ranker output."""

import argparse
import asyncio
import fcntl
import json
from typing import Any

from eval.audit.data import save
from eval.feed.collect import Meter, judge
from eval.feed.extract import extract
from eval.fusion.sample import HOME, PROFILES, ROOT, inputs


async def run(live: bool) -> None:
    with (HOME / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meter = Meter(live, directory=HOME)
        cards = inputs()
        for phase in ("judge", "event"):

            async def process(i: int, mode: str = phase) -> dict[str, Any]:
                if mode == "judge":
                    return await judge(meter, i, cards[i], tasks=PROFILES)
                return await extract(meter, i, cards[i])

            results = []
            for start in range(0, len(cards), 5):
                batch = await asyncio.gather(
                    *(process(i) for i in range(start, start + 5)), return_exceptions=True
                )
                for x in batch:
                    if isinstance(x, BaseException):
                        raise x
                    results.append(x)
                print(phase, len(results), meter.used, flush=True)
            if phase == "judge":
                target = ROOT / "machine.json"
                if target.exists() and json.loads(target.read_text()) != results:
                    raise ValueError("Label drift")
                save(target, results)
                save(
                    ROOT / "disputes.json",
                    [
                        {"event": i, "profile": j, "votes": v, "label": r["labels"][j]}
                        for i, r in enumerate(results)
                        for j, v in enumerate(r["votes"])
                        if len(v) > 2
                    ],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true")
    asyncio.run(run(p.parse_args().live))
