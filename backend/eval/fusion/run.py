"""Generate rankings offline. This module does not read relevance judgments."""

import asyncio
from statistics import median
from time import perf_counter
from typing import Any

from eval.agent.world import USER_ID, World
from eval.audit.data import save
from eval.feed.center import centered
from eval.feed.collect import Meter
from eval.feed.compare import NOW, Local, catalog
from eval.fusion.sample import HOME, PROFILES, ROOT, inputs
from eventmind.application.ports.recommender import UserPrefs
from eventmind.application.recommender.meaning import relevance
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import build_user_context, event_to_features
from eventmind.domain.events.availability import Availability
from eventmind.domain.events.entities import Event
from eventmind.domain.recommender.user_model import UserProfile, profile_embedding_text


def fuse(primary: list[int], secondary: list[int], k: int) -> list[int]:
    if k <= 0:
        return []
    first = {i: j for j, i in enumerate(dict.fromkeys(primary), 1)}
    second = {i: j for j, i in enumerate(dict.fromkeys(secondary), 1)}

    def key(i: int) -> tuple[float, int, int]:
        score = sum(1 / (60 + source[i]) for source in (first, second) if i in source)
        return -score, first.get(i, len(first) + 1), i

    return sorted(first.keys() | second.keys(), key=key)[:k]


async def evaluate(
    w: World, availability: Availability | None = None, *, full_order: bool = False
) -> dict[str, Any]:
    user = w.user.embedding
    assert user is not None
    profile = w.user.profile
    prefs = UserPrefs(
        embedding=user,
        interests=profile.interests,
        anti_interests=profile.anti_interests,
        skill_gaps=profile.skill_gaps,
    )
    ctx = build_user_context(prefs, {})

    async def shortlist(limit: int) -> list[Event]:
        return await w.generate(
            user_embedding=user,
            city=None,
            limit=limit,
            now=NOW,
            exclude_interacted_by=USER_ID,
            topic_codes=tuple(sorted(ctx.topics | ctx.skill_gaps)),
            excluded_topics=tuple(prefs.anti_interests),
            availability=availability,
        )

    def indices(events: list[Event]) -> list[int]:
        return [e.id - 1 for e in events if e.id is not None]

    durations = {}
    start = perf_counter()
    eligible = await shortlist(len(w.events))
    allowed = indices(eligible)

    def rerank(ids: list[int], semantic: bool = False) -> list[int]:
        pool = [event_to_features(w.events[i + 1]) for i in ids]
        if semantic:
            for f in pool:
                f.semantic = values[f.id - 1]
        return [
            x.event_id - 1 for x in HybridRanker().rank(ctx, pool, {}, now=NOW, limit=len(pool))
        ]

    current = rerank(allowed)[:5]
    durations["current"] = perf_counter() - start
    start = perf_counter()
    values: dict[int, float] = {}
    for i in allowed:
        value = relevance(user, w.events[i + 1], Local.model_version)
        if value is None:
            raise ValueError("Missing semantic data")
        values[i] = value
    semantic = sorted(values, key=lambda i: (-values[i], i))
    durations["semantic_scan"] = perf_counter() - start
    retrieval = {}
    for k in (10, 20):
        start = perf_counter()
        default = indices(await shortlist(k))
        other = semantic[:k]
        merged = fuse(default, other, k)
        durations[f"selection{k}"] = perf_counter() - start
        retrieval[str(k)] = {
            "current": default,
            "semantic": other,
            "union": sorted(set(default + other)),
            "merged": merged,
        }
    primary = rerank(retrieval["20"]["current"])[:5]
    h1 = rerank(allowed, True)[:5]
    start = perf_counter()
    combined = retrieval["20"]["merged"]
    base = rerank(combined)
    focus = rerank(combined, True)
    fusion = fuse(base, focus, 5)
    durations["combine_ranking"] = perf_counter() - start
    start = perf_counter()
    passed = bool(eligible and await centered(eligible, profile, user))
    durations["gate"] = perf_counter() - start
    results = {
        "current": current,
        "H1": h1,
        "current20": primary,
        "merged20": base[:5],
        "fusion": fusion,
        "H5": fusion if passed else [],
    }
    return {
        **({"order": fuse(base, focus, len(combined))} if full_order else {}),
        "retrieval": retrieval,
        "results": results,
        "passed": passed,
        "ms": {k: round(v * 1000, 3) for k, v in durations.items()},
    }


async def run() -> None:
    meter = Meter(False, directory=HOME)
    enc = Local()
    events, _ = await catalog(meter, enc, inputs())
    output = []
    for goal, interests in PROFILES:
        w = World(events, now=NOW)
        w.user.profile = UserProfile(USER_ID, goals=[goal], interests=interests)
        w.user.embedding = await enc.embed_text(profile_embedding_text(w.user.profile))
        output.append(await evaluate(w))
        print(len(output), flush=True)
    save(ROOT / "rankings.json", output)
    cost = {}
    for phase in ("judge", "event"):
        calls = [r for k, r in meter.history.items() if k.startswith(phase + "/")]
        cost[phase] = {
            "count": len(calls),
            "tokens": [sum(x["tokens"][i] for x in calls) for i in (0, 1)],
            "micro": sum(x["micro"] for x in calls),
            "median_s": median(x["seconds"] for x in calls if x["seconds"]),
        }
    save(ROOT / "cost.json", cost)


if __name__ == "__main__":
    asyncio.run(run())
