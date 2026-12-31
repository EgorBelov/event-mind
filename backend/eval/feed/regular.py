"""Штатная лента до и после трёх реакций, без доступа к модели оценки."""
import asyncio
import json
import random
from hashlib import sha256
from itertools import combinations
from statistics import mean, median
from time import perf_counter
from typing import Any

from eval.agent.world import USER_ID, FixedClock, World
from eval.feed.collect import ROOT, Meter, inputs
from eval.feed.compare import NOW, Local, catalog, metrics
from eval.feed.regular_labels import CASES, LABELS
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker, ScoredEvent
from eventmind.application.recommender.use_cases import GetRecommendations, RecordInteraction
from eventmind.domain.events.entities import Event
from eventmind.domain.recommender.user_model import UserProfile, profile_embedding_text
from eventmind.domain.recommender.weights import ScoringWeights

Row = dict[str, Any]
KEYS = ("precision", "recall", "ndcg", "first", "overlap", "size")


class Repeatable(HybridRanker):
    def __init__(self, seed: int):
        super().__init__()
        self.seed = seed

    def rank(self, *args: Any, **kwargs: Any) -> list[ScoredEvent]:
        return super().rank(*args, **kwargs, rng=random.Random(self.seed))


def summarize(runs: list[list[int]], labels: list[int], excluded: set[int]) -> Row:
    eligible = [0 if i in excluded else g for i, g in enumerate(labels)]
    scores = [metrics(ids[:5], eligible) for ids in runs]
    tops = [s["top"] for s in scores]
    for ids in runs:
        assert len(set(ids)) == len(ids) and all(0 <= i < len(labels) for i in ids)
    return {
        "n": scores[0]["n"],
        "violations": sum(len(set(ids) & excluded) for ids in runs),
        "size": mean(map(len, runs)),
        "precision": mean(s["precision"] for s in scores),
        "recall": mean(s["recall"] for s in scores) if scores[0]["n"] else None,
        "ndcg": mean(s["ndcg"] for s in scores) if any(eligible) else None,
        "first": mean(bool(t) and eligible[t[0]] >= 2 for t in tops),
        "overlap": mean(len(set(a) & set(b)) / 5 for a, b in combinations(tops, 2)),
        "top": tops,
        "missed": [i for i, g in enumerate(eligible) if g >= 2 and not any(i in t for t in tops)],
    }


async def evaluate(events: list[Event], encoder: Local, refs: list[Row], warm: bool,
                   *, reset_vector: bool = False) -> Row:
    rows = []
    times = []
    clock = FixedClock(NOW)
    for j, (role, level, stack, interests, anti, goal, history) in enumerate(CASES):
        profile = UserProfile(
            USER_ID, role=role, level=level, stack=stack, interests=interests,
            anti_interests=anti, goals=[goal],
        )
        profile.embedding = await encoder.embed_text(profile_embedding_text(profile))
        pool = [e for i, e in enumerate(events) if warm or i not in history]
        forbidden = set(history) | {
            i for i, e in enumerate(events)
            if set(anti).intersection(e.topics + [s.lower().strip() for s in e.tech_stack])
        }
        runs = []
        for seed in range(20):
            world = World(pool, now=NOW)
            world.user.profile = profile
            world.user.embedding = profile.embedding
            weights = ScoringWeights()
            if warm:
                feedback = RecordInteraction(world.uow, world.cache, clock, weights)
                for i, action in zip(history, ("save", "like", "dislike"), strict=True):
                    await feedback.execute(USER_ID, i + 1, action)
                if reset_vector:
                    world.user.embedding = profile.embedding
            feed = GetRecommendations(
                world.uow, world, Repeatable(seed), world.cache, clock, RecommenderConfig(), weights
            )
            start = perf_counter()
            runs.append([item.event_id - 1 for item in await feed.execute(USER_ID)])
            times.append((perf_counter() - start) * 1000)
        rows.append(summarize(runs, [r["labels"][j] for r in refs], forbidden))
    group = [r for r in rows if r["n"] >= 5]
    return {
        "profiles": rows,
        "eligible": len(group),
        "mean": {k: mean(r[k] for r in group) for k in KEYS} if group else {},
        "violations": sum(r["violations"] for r in rows),
        "median_ms": round(median(times), 3),
    }


async def main() -> None:
    cards = inputs()
    refs = json.loads(LABELS.read_text())
    assert [r["hash"] for r in refs] == [sha256(json.dumps(c).encode()).hexdigest() for c in cards]
    encoder = Local()
    events, _ = await catalog(Meter(False), encoder, cards)
    output = {}
    for warm in (False, True):
        result = await evaluate(events, encoder, refs, warm)
        print(warm, result["mean"], result["violations"], result["median_ms"])
        output["history" if warm else "profile"] = result
    (ROOT / "regular_report.json").write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
