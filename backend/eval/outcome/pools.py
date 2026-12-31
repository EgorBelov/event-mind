"""Reconstruct the full H5 order, with no reference reader."""

import asyncio
import json
from typing import Any

from eval.agent.world import USER_ID, World
from eval.audit.data import digest, save
from eval.feed import collect as old
from eval.feed.compare import NOW, Local, catalog
from eval.fusion import sample as new
from eval.fusion.run import evaluate
from eval.outcome.collect import ROOT, TASKS, cards
from eventmind.domain.recommender.user_model import UserProfile, profile_embedding_text


def tasks(name: str) -> list[list[Any]]:
    return [*(old.profiles if name == "older" else new.PROFILES), *TASKS[name]]


async def generate() -> None:
    output = {}
    enc = Local()
    for name in TASKS:
        first = name == "older"
        meter = old.Meter(False, directory=old.DIR if first else new.HOME)
        rows = cards(name)
        events, _ = await catalog(meter, enc, rows)
        historic = json.loads((new.ROOT / ("older.json" if first else "rankings.json")).read_text())
        if first:
            historic = historic["rankings"]
        scores = []
        for j, (goal, interests) in enumerate(tasks(name)):
            w = World(events, now=NOW)
            w.user.profile = UserProfile(USER_ID, goals=[goal], interests=interests)
            w.user.embedding = await enc.embed_text(profile_embedding_text(w.user.profile))
            r = await evaluate(w, full_order=True)
            assert r["order"][:5] == r["results"]["fusion"]
            assert sorted(r["order"]) == sorted(r["retrieval"]["20"]["merged"])
            if j < len(historic):
                assert r["results"] == historic[j]["results"]
                assert r["retrieval"] == historic[j]["retrieval"]
            scores.append(
                {
                    "task": digest(json.dumps([goal, interests])),
                    "ids": r["order"],
                    "H5": r["results"]["H5"],
                    "current": r["results"]["current"],
                }
            )
            print(name, j, flush=True)
        output[name] = {"hashes": [digest(json.dumps(x)) for x in rows], "rows": scores}
    save(ROOT / "pools.json", output)


if __name__ == "__main__":
    asyncio.run(generate())
