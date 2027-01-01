"""One fixed shortlist per scenario, offline by default."""
import asyncio
import json
import random
import sys
from hashlib import sha256
from statistics import mean
from typing import Any, cast

from eval.agent.world import USER_ID, FixedClock, World
from eval.feed import absence_labels, regular_labels, switch_labels
from eval.feed.collect import ROOT, Meter, inputs
from eval.feed.compare import NOW, catalog
from eval.feed.regular import Repeatable
from eval.feed.request_check import Encoder, Replay, grade, scheduled
from eval.feed.request_labels import ANSWERS, PHRASES
from eval.feed.utility_data import FRESH, HOME, Row, Series, check, source_cards
from eventmind.application.ports.llm import LLMGateway
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.profile import ApplyProfileChanges
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import (
    GetRecommendations,
    RecordInteraction,
    build_user_context,
    event_to_features,
)
from eventmind.application.recommender.utility import Mode, Verdict, messages, select
from eventmind.application.search.use_cases import NlSearch
from eventmind.domain.events.entities import Event
from eventmind.domain.events.labels import skill_code
from eventmind.domain.recommender.scoring import RankingStrategy
from eventmind.domain.recommender.user_model import (
    ProfileChanges,
    UserProfile,
    profile_embedding_text,
)
from eventmind.domain.recommender.weights import ScoringWeights

CLOCK = FixedClock(NOW)
WEIGHTS = ScoringWeights()
ENC = Encoder()


def ids(events: list[Event]) -> list[int]:
    return [int(e.id or 0) - 1 for e in events]


async def compare(m: Series, name: str, mode: Mode, pool: list[Event], world: World,
                  labels: list[int], excluded: set[int], controls: dict[str, list[int]],
                  query: str = "") -> Row:
    votes: dict[str, int] = {}
    fallback = False
    order = []
    if pool:
        msg = messages(mode, pool, world.user.profile, world.user.stats, query)
        verdict = await m.call(name, msg, Verdict)
        votes = verdict.grades
        try:
            order = ids(select(pool, verdict))
        except ValueError:
            fallback = True
            order = next(iter(controls.values()))
    scores = {k: grade(v, labels, excluded) for k, v in {**controls, "flash": order}.items()}
    assert not excluded.intersection(ids(pool))
    useful = {i for i, g in enumerate(labels) if g >= 2} - excluded
    return {"name": name, "fallback": fallback, "pool": ids(pool), "votes": votes, "scores": scores,
                "lost_before": sorted(useful.difference(ids(pool))),
                "rejected": sorted(useful.intersection(ids(pool)).difference(order)),
                "below": sorted(useful.intersection(order[5:]))}


def profile(case: list[Any]) -> UserProfile:
    role, level, stack, interests, anti, goal = case[:6]
    return UserProfile(USER_ID, role=role, level=level, stack=stack, interests=interests,
                       anti_interests=anti, goals=[goal])


async def feed_pool(events: list[Event], refs: list[Row], cases: list[Any],
                    index: int, mode: str, regular: bool, *,
                    ranker: HybridRanker | None = None) -> tuple[World, list[Event], set[int]]:
    previous = index ^ 1 if mode == "switch" else index
    old, target = profile(cases[previous]), profile(cases[index])
    history = cases[index][6] if regular else [
        i for i, row in enumerate(refs) if row["labels"][previous] >= 2
    ][:2]
    world = World(events, now=NOW)
    old.embedding = await ENC.embed_text(profile_embedding_text(old))
    world.user.profile = old
    world.user.embedding = old.embedding
    feedback = RecordInteraction(world.uow, world.cache, CLOCK, WEIGHTS)
    for i, action in zip(history, ("save", "like", "dislike"), strict=False):
        await feedback.execute(USER_ID, i + 1, action)
    if mode == "switch":
        await ApplyProfileChanges(world.uow, ENC, world.cache, CLOCK).execute(
            USER_ID, ProfileChanges(
                add_interests=tuple(target.interests), remove_interests=tuple(old.interests),
                add_goals=tuple(target.goals), remove_goals=tuple(old.goals),
            ))
        assert world.user.profile.goals == target.goals
    blocked = set(map(skill_code, target.anti_interests))
    excluded = set(history) | {i for i, e in enumerate(events)
                               if blocked.intersection(map(skill_code, e.topics + e.tech_stack))}
    uc = GetRecommendations(world.uow, world, ranker or Repeatable(0), world.cache, CLOCK,
                            RecommenderConfig(), WEIGHTS)
    items = await uc.execute(USER_ID)
    pool = [world.events[r.event_id] for r in items]
    return world, pool, excluded


async def feed(m: Series, events: list[Event], refs: list[Row], cases: list[Any],
               index: int, mode: str, regular: bool) -> Row:
    world, pool, excluded = await feed_pool(events, refs, cases, index, mode, regular)
    async with world.uow() as uow:
        prefs = await uow.get_user_prefs(USER_ID)
    context = build_user_context(prefs, world.user.stats)
    controls = {"hybrid": ids(pool)}
    strategies: list[RankingStrategy] = ["rules", "focused"]
    for strategy in strategies:
        ranked = HybridRanker(strategy=strategy).rank(
            context, list(map(event_to_features, pool)), world.user.stats,
            now=NOW, limit=20, rng=random.Random(0))
        controls[strategy] = [r.event_id - 1 for r in ranked]
    return await compare(m, f"{mode}/{index}", "feed", pool, world,
                         [r["labels"][index] for r in refs], excluded, controls)


async def request(m: Series, events: list[Event], refs: list[Row], answers: list[Row],
                  index: int, mode: Mode, group: str, col: int) -> Row:
    world = World(events, now=NOW)
    world.user.profile.interests = ["backend"]
    query = answers[index]["phrase"]
    if mode == "task":
        uc = GetRecommendations(world.uow, world, Repeatable(0), world.cache, CLOCK,
                                RecommenderConfig(), WEIGHTS, encoder=ENC)
        base = [x.event_id - 1 for x in await uc.execute(USER_ID, intent=query)]
        pool = await world.generate(user_embedding=await ENC.embed_once(query), city=None,
                                    require_embedding=True, now=NOW, limit=20)
    else:
        llm = cast(LLMGateway, Replay(answers[index]["answer"]))
        search = NlSearch(llm, world, CLOCK, world.cache, ENC)
        pool = (await search.execute(query, limit=20)).results
        base = ids(pool)
    return await compare(m, f"{mode}{group}/{index}", mode, pool, world,
                         [r["labels"][col] for r in refs], set(), {"current": base}, query)


def summary(rows: list[Row]) -> Row:
    out = {}
    for method in rows[0]["scores"]:
        values = [r["scores"][method] for r in rows]
        full = [v for v in values if v["n"] >= 5]
        few = [v for v in values if 0 < v["n"] < 5]
        none = [v for v in values if v["n"] == 0]
        out[method] = dict(
            groups=list(map(len, [full, few, none])),
            **{k: round(mean(v[k] for v in full), 4) if full else None
               for k in ("precision", "recall", "ndcg")},
            first=sum(bool(v["grades"]) and v["grades"][0] >= 2 for v in full),
            sparse=round(mean(v["recall"] for v in few), 4) if few else None,
            extra=sum(g < 2 for v in few for g in v["grades"]),
            empty=sum(not v["size"] for v in none), solved=sum(v["solved"] for v in values),
            violations=sum(len(v["violations"]) for v in values))
    return out


async def run(live: bool, fresh: bool) -> None:
    await check(live)
    name = "test" if fresh else "dev"
    m = Series(HOME / (name + "_keys"), live, 70 if fresh else 96)
    if not fresh:
        m.used += 320000
    output: Row = {}
    path = ROOT / f"utility_{name}.json"

    async def group(key: str, jobs: list[Any]) -> None:
        rows = []
        for i in range(0, len(jobs), 4):
            rows.extend(await asyncio.gather(*jobs[i:i+4]))
        output[key] = {"rows": rows, "summary": summary(rows)}
        print(key, summary(rows), m.used, flush=True)
        path.write_text(json.dumps({"output": output, "usage": m.usage()}, separators=(",", ":")))

    if fresh:
        locked = json.loads((HOME / "blind.json").read_text())
        data = source_cards()
        refs = locked["votes"]
        events, _ = await catalog(Meter(False, directory=HOME / "blind"), ENC, data)
        cases = FRESH
        answers = locked["filters"]
        (ROOT / "utility_blind.json").write_text(json.dumps(locked, separators=(",", ":")))
    else:
        data = inputs()
        refs = json.loads(regular_labels.LABELS.read_text())
        events, _ = await catalog(Meter(False), ENC, data)
        cases = regular_labels.CASES
        answers = json.loads(ANSWERS.read_text())[:len(PHRASES)]
    assert [r["hash"] for r in refs] == [sha256(json.dumps(c).encode()).hexdigest() for c in data]
    await group("feed", [feed(m, events, refs, cases, i, "feed", not fresh)
                         for i in range(len(cases))])
    if fresh:
        transfer, other, changed = events, refs, cases
    else:
        transfer, _ = await catalog(Meter(False, directory=switch_labels.PATH), ENC,
                                    switch_labels.cards())
        other = json.loads(switch_labels.LABELS.read_text())
        changed = switch_labels.CASES
    await group("switch", [feed(m, transfer, other, changed, i, "switch", False)
                           for i in range(len(changed))])
    if not fresh:
        events = await scheduled(ENC, data)
        refs = json.loads((ROOT / "machine.json").read_text())
    for mode in ("task", "search"):
        await group(mode, [request(m, events, refs, answers, i, mode, "",
                                    i % 8 + (8 if fresh else 0)) for i in range(len(answers))])
        if not fresh:
            rare = json.loads(absence_labels.LABELS.read_text())
            await group(mode + "_rare", [
                request(m, events, rare["votes"], rare["filters"], i, mode, "_rare", i)
                for i in range(len(rare["filters"]))])


if __name__ == "__main__":
    asyncio.run(run("--live" in sys.argv, "--fresh" in sys.argv))
