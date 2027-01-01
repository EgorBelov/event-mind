"""Проверка обычной ленты и последствий смены интересов без сети."""
import argparse
import asyncio
import json
from collections.abc import Callable, Sequence
from hashlib import sha256
from statistics import mean, median
from time import perf_counter
from typing import Any

from eval.agent.world import USER_ID, FixedClock, World
from eval.feed.collect import ROOT, Meter
from eval.feed.compare import NOW, Local, catalog
from eval.feed.regular import KEYS, Repeatable, Row, summarize
from eval.feed.switch_labels import CASES, LABELS, PATH, cards
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.profile import ApplyProfileChanges
from eventmind.application.recommender.use_cases import GetRecommendations, RecordInteraction
from eventmind.domain.events.entities import Event
from eventmind.domain.events.labels import skill_code
from eventmind.domain.recommender.user_model import (
    ProfileChanges,
    UserProfile,
    profile_embedding_text,
)
from eventmind.domain.recommender.weights import ScoringWeights


class Cached(Local):
    def __init__(self) -> None:
        self.vectors: dict[str, list[float]] = {}

    async def embed_text(self, text: str) -> list[float]:
        if text not in self.vectors:
            self.vectors[text] = await super().embed_text(text)
        return self.vectors[text]


def profile(j: int, cases: Sequence[Any] = CASES) -> UserProfile:
    role, level, stack, interests, anti, goal = cases[j]
    return UserProfile(USER_ID, role=role, level=level, stack=stack, interests=interests,
                       anti_interests=anti, goals=[goal])


async def evaluate(
    events: list[Event], encoder: Local, refs: list[Row], mode: str, *,
    cases: Sequence[Any] = CASES,
    after_edit: Callable[[World, UserProfile], None] | None = None,
) -> Row:
    rows = []
    times = []
    clock = FixedClock(NOW)
    weights = ScoringWeights()
    for j in range(len(cases)):
        previous = j if mode == "stable" else j ^ 1
        old, target = profile(previous, cases), profile(j, cases)
        history = [i for i, r in enumerate(refs) if r["labels"][previous] >= 2][:2]
        if mode == "cold":
            history = []
        change = mode in ("switch", "block", "stable")
        pool = [e for i, e in enumerate(events) if change or i not in history]
        banned = old.interests if mode == "block" else []
        forbidden = set(history) | {
            i for i, e in enumerate(events)
            if set(map(skill_code, banned)).intersection(map(skill_code, e.topics + e.tech_stack))
        }
        runs = []
        for seed in range(20):
            world = World(pool, now=NOW)
            start = profile(previous if change else j, cases)
            start.embedding = await encoder.embed_text(profile_embedding_text(start))
            world.user.profile = start
            world.user.embedding = start.embedding
            feed = GetRecommendations(
                world.uow, world, Repeatable(seed), world.cache, clock, RecommenderConfig(), weights
            )
            if change:
                feedback = RecordInteraction(world.uow, world.cache, clock, weights)
                for i, action in zip(history, ("save", "like"), strict=False):
                    await feedback.execute(USER_ID, i + 1, action)
                await feed.execute(USER_ID)
                await ApplyProfileChanges(world.uow, encoder, world.cache, clock).execute(
                    USER_ID, ProfileChanges(
                        add_interests=tuple(target.interests),
                        remove_interests=tuple(old.interests),
                        add_goals=tuple(target.goals), remove_goals=tuple(old.goals),
                        add_anti_interests=tuple(banned),
                    )
                )
                saved = world.user.profile
                assert saved.interests == target.interests and saved.goals == target.goals
                assert saved.anti_interests == banned
                if after_edit:
                    after_edit(world, start)
            t = perf_counter()
            runs.append([x.event_id - 1 for x in await feed.execute(USER_ID)])
            times.append((perf_counter() - t) * 1000)
        row = summarize(runs, [r["labels"][j] for r in refs], forbidden)
        rows.append(dict(row, history=history, excluded=sorted(forbidden)))
    group = [r for r in rows if r["n"] >= 5]
    return {
        "profiles": rows,
        "eligible": len(group),
        "mean": {k: mean(r[k] for r in group) for k in KEYS} if group else {},
        "violations": sum(r["violations"] for r in rows),
        "median_ms": round(median(times), 3),
    }


async def main(devoxx: bool) -> None:
    data = cards()
    refs = json.loads(LABELS.read_text())
    assert [r["hash"] for r in refs] == [sha256(json.dumps(c).encode()).hexdigest() for c in data]
    if devoxx:
        data, refs = data[:30], refs[:30]
    encoder = Cached()
    events, _ = await catalog(Meter(False, directory=PATH), encoder, data)
    output = {}
    for mode in ("cold", "paired", "switch", "block"):
        result = await evaluate(events, encoder, refs, mode)
        print(mode, result["eligible"], result["mean"], result["violations"], flush=True)
        output[mode] = result
    name = "switch_devoxx.json" if devoxx else "switch_report.json"
    (ROOT / name).write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--devoxx", action="store_true")
    asyncio.run(main(parser.parse_args().devoxx))
