"""Синтетические контрольные каталоги с ответом около границы отбора."""

import argparse
import asyncio
import json
from dataclasses import replace
from datetime import timedelta
from itertools import combinations, product
from statistics import mean

from eval.agent.world import USER_ID, FixedClock, World
from eval.feed.collect import ROOT
from eval.feed.compare import NOW
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import GetRecommendations, RecordInteraction
from eventmind.application.recommender.week import PreviewWeek
from eventmind.domain.events.availability import Availability, WeekAvailability
from eventmind.domain.events.entities import Event
from eventmind.domain.events.labels import skill_code
from eventmind.domain.recommender.feedback import HideReason
from eventmind.domain.recommender.replacement import replacement_reason
from eventmind.domain.recommender.weights import ScoringWeights

START = NOW + timedelta(hours=1)
HOUR = timedelta(hours=1)
BASE = Event(
    id=1,
    title="Встреча",
    source="fixture",
    date="",
    description="",
    format="online",
    city="any",
    level="middle",
    topics=["first"],
    event_type="lecture",
    quality_score=10,
    embedding=[1.0],
    start_at=START,
    end_at=START + HOUR,
)
SPAN = WeekAvailability((Availability(START, START + 4 * HOUR),))
LIMITS = (1, 5, 100)
OPTIONS: dict[HideReason, Event] = {
    "known": replace(BASE, level="advanced"),
    "hard": replace(BASE, level="beginner"),
    "practice": replace(BASE, event_type="workshop"),
    "time": replace(BASE, start_at=START + HOUR, end_at=START + HOUR * 2),
    "topic": replace(BASE, topics=["other"]),
}


async def replacement(limit: int, reason: HideReason, offset: int) -> dict[str, object]:
    cards = [BASE] + [replace(BASE, id=i + 2, quality_score=8) for i in range(limit + offset)]
    if offset <= 0:
        cards.append(replace(OPTIONS[reason], id=len(cards) + 1, quality_score=1))
    valid = [e.id for e in cards if replacement_reason(BASE, e, reason, now=NOW)]
    world = World(cards, now=NOW)
    clock = FixedClock(NOW)
    weights = ScoringWeights()
    feed = GetRecommendations(
        world.uow,
        world,
        HybridRanker(),
        world.cache,
        clock,
        RecommenderConfig(candidate_limit=limit),
        weights,
    )
    first = (await feed.execute(USER_ID))[0]
    assert first.event_id == 1
    await RecordInteraction(world.uow, world.cache, clock, weights).execute(
        USER_ID, 1, "hide", reason=reason, scope="event"
    )
    assert (await feed.replacement(USER_ID + 1, 1, first.feed_id)).item is None
    item = (await feed.replacement(USER_ID, 1, first.feed_id)).item
    assert not item or item.event_id in valid
    return {
        "limit": limit,
        "reason": reason,
        "valid": valid,
        "found": item.event_id if item else None,
    }


async def week(limit: int, budget: int, gap: int, long: bool) -> dict[str, object]:
    cards = [
        replace(
            BASE,
            id=i + 1,
            topics=["first"] if long else ["other"],
            end_at=START + (3 if long else 1) * HOUR,
        )
        for i in range(limit)
    ]
    cards += [
        replace(BASE, id=limit + 1, quality_score=2),
        replace(
            BASE,
            id=limit + 2,
            quality_score=1,
            topics=[],
            tech_stack=["Second Tool"],
            start_at=START + 2 * HOUR,
            end_at=START + 3 * HOUR,
        ),
    ]
    skills = ["first", "second_tool"]

    def coverage(plan: tuple[Event, ...]) -> int:
        duration = timedelta()
        previous = None
        found: set[str] = set()
        for event in plan:
            if not event.start_at or not event.end_at:
                return -1
            if previous and event.start_at - previous < timedelta(minutes=gap):
                return -1
            previous = event.end_at
            duration += event.end_at - event.start_at
            found.update(map(skill_code, event.topics + event.tech_stack))
        return len(found.intersection(skills)) if duration <= timedelta(minutes=budget) else -1

    # Все карточки внутри окна, с одинаковым уровнем, в порядке старта.
    optimum = max(coverage(p) for size in (1, 2) for p in combinations(cards, size))
    world = World(cards, now=NOW)
    service = PreviewWeek(
        world.uow,
        world,
        HybridRanker(),
        FixedClock(NOW),
        RecommenderConfig(candidate_limit=limit),
        ScoringWeights(),
    )
    plan = await service.execute(
        USER_ID, SPAN, skills=skills, budget_minutes=budget, break_minutes=gap
    )
    achieved = coverage(tuple(s.event for s in plan.steps))
    assert 0 <= achieved <= optimum and not world.user.interactions
    return {
        "limit": limit,
        "budget": budget,
        "gap": gap,
        "long": long,
        "achieved": achieved,
        "optimum": optimum,
        "ratio": achieved / optimum,
    }


async def main(baseline: bool) -> None:
    swaps = [await replacement(n, r, o) for n, r, o in product(LIMITS, OPTIONS, (-1, 0, 1))]
    plans = [await week(*args) for args in product(LIMITS, (60, 120), (0, 15), (True, False))]
    print(sum(bool(x["found"]) for x in swaps), mean(float(str(x["ratio"])) for x in plans))
    path = ROOT / ("boundaries_before.json" if baseline else "boundaries_after.json")
    with path.open("x" if baseline else "w") as stream:
        json.dump({"replacement": swaps, "week": plans}, stream, indent=1)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    asyncio.run(main(parser.parse_args().baseline))
