"""Полный перебор по сохранённым признакам докладов с условным расписанием."""

import asyncio
import json
import random
from dataclasses import replace
from datetime import timedelta
from itertools import combinations, product
from statistics import mean

from eval.agent.world import USER_ID, FixedClock, World
from eval.feed.boundaries import BASE, HOUR, OPTIONS, START
from eval.feed.collect import ROOT
from eval.feed.compare import NOW
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.snapshots import Decision, save_decisions
from eventmind.application.recommender.use_cases import GetRecommendations, RecordInteraction
from eventmind.application.recommender.week import PreviewWeek
from eventmind.domain.events.availability import Availability, WeekAvailability
from eventmind.domain.events.entities import Event, event_level
from eventmind.domain.events.labels import skill_code
from eventmind.domain.recommender.replacement import replacement_reason
from eventmind.domain.recommender.weights import ScoringWeights


def catalog(seed: int = 0) -> list[Event]:
    events = []
    rows = json.loads((ROOT / "plan_features.json").read_text())
    if seed:
        random.Random(seed).shuffle(rows)
    for i, data in enumerate(rows):
        start = START + timedelta(minutes=30 * i)
        events.append(
            replace(
                BASE,
                id=i + 1,
                start_at=start,
                embedding=None,
                end_at=start + timedelta(minutes=30 * (1 + i % 3)),
                **data,
            )
        )
    return events


def coverage(plan: tuple[Event, ...], wanted: set[str], budget: int, gap: int) -> int:
    covered: set[str] = set()
    minutes = 0.0
    for event in plan:
        assert event.start_at and event.end_at
        minutes += (event.end_at - event.start_at).total_seconds() / 60
        tags = wanted.intersection(map(skill_code, event.topics + event.tech_stack))
        if not tags:
            return -1
        if covered:
            first = plan[0]
            assert first.end_at
            if event.start_at < first.end_at + timedelta(minutes=gap):
                return -1
            if covered & tags and (event_level(first) or 0) > (event_level(event) or 4):
                return -1
        covered.update(tags)
    return len(covered) if minutes <= budget else -1


async def run(limit: int) -> dict[str, object]:
    events = catalog()
    config = RecommenderConfig(candidate_limit=limit)
    weights, clock = ScoringWeights(), FixedClock(NOW)
    rates = {}
    for reason in OPTIONS:
        possible = found = 0
        missed = []
        for original in events:
            eid = original.id
            assert eid
            valid = {e.id for e in events if replacement_reason(original, e, reason, now=NOW)}
            possible += bool(valid)
            world = World(events, now=NOW)
            feed = GetRecommendations(
                world.uow, world, HybridRanker(), world.cache, clock, config, weights
            )
            version = "a" * 24
            await save_decisions(
                world.cache, USER_ID, version, {eid: Decision([], {}, [])}, ttl=900
            )
            await RecordInteraction(world.uow, world.cache, clock, weights).execute(
                USER_ID, eid, "hide", reason=reason, scope="event"
            )
            result = await feed.replacement(USER_ID, eid, version)
            if result.item:
                assert result.item.event_id in valid
                found += 1
            elif valid:
                missed.append(eid)
        rates[reason] = {"possible": possible, "found": found, "missed": missed}
    return {"replacement": rates, **await week_report(events, limit)}


async def week_report(events: list[Event], limit: int) -> dict[str, object]:
    config = RecommenderConfig(candidate_limit=limit)
    weights, clock = ScoringWeights(), FixedClock(NOW)
    world = World(events, now=NOW)
    preview = PreviewWeek(world.uow, world, HybridRanker(), clock, config, weights)
    span = WeekAvailability((Availability(START, START + 30 * HOUR),))
    cases = json.loads((ROOT / "regular.json").read_text())
    plans = []
    for i, budget, gap in product(range(0, len(cases), 2), (60, 120), (0, 15)):
        skills = cases[i][3] + cases[i + 1][3]
        wanted = set(map(skill_code, skills))
        optimum = max(
            coverage(p, wanted, budget, gap)
            for size in (0, 1, 2)
            for p in combinations(events, size)
        )
        plan = await preview.execute(
            USER_ID, span, skills=skills, budget_minutes=budget, break_minutes=gap
        )
        actual = coverage(tuple(x.event for x in plan.steps), wanted, budget, gap)
        assert 0 <= actual <= optimum
        plans.append((actual, optimum))
    return {"plans": plans, "coverage": mean(a / b for a, b in plans if b)}


async def main() -> None:
    reports = {str(limit): await run(limit) for limit in (5, 100)}
    for seed in range(1, 5):
        reports[f"schedule_{seed}"] = await week_report(catalog(seed), 5)
    print(json.dumps(reports, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
