"""Unmodified H5 on older development inputs. Never open the held-out catalog."""

import asyncio
import json
from hashlib import sha256
from typing import Any

from eval.agent.world import USER_ID, World
from eval.audit.data import save
from eval.feed.collect import ROOT as OLD
from eval.feed.collect import Meter, inputs, profiles
from eval.feed.compare import NOW, Local, catalog
from eval.fusion.report import summarize
from eval.fusion.run import evaluate
from eval.fusion.sample import ROOT
from eventmind.domain.recommender.user_model import UserProfile, profile_embedding_text


def check(rows: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = json.loads((OLD / "report.json").read_text())["results"]
    for arm in ("current", "H1"):
        assert [x["results"][arm] for x in rows] == [x["top"] for x in baseline[arm]["profiles"]]
    refs = json.loads((OLD / "machine.json").read_text())
    grades = [[r["labels"][j] for r in refs] for j in range(len(profiles))]
    return summarize(rows, grades)


async def run() -> None:
    cards = inputs()
    refs = json.loads((OLD / "machine.json").read_text())
    assert [r["hash"] for r in refs] == [sha256(json.dumps(c).encode()).hexdigest() for c in cards]
    enc = Local()
    events, _ = await catalog(Meter(False), enc, cards)
    rows = []
    for goal, interests in profiles:
        w = World(events, now=NOW)
        w.user.profile = UserProfile(USER_ID, goals=[goal], interests=interests)
        w.user.embedding = await enc.embed_text(profile_embedding_text(w.user.profile))
        rows.append(await evaluate(w))
    summary = check(rows)
    save(ROOT / "older.json", {"rankings": rows, "summary": summary})
    print(summary["ranking"]["H5"]["mean"])


if __name__ == "__main__":
    asyncio.run(run())
