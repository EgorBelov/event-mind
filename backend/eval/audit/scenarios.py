"""Малые каталоги с известными ограничениями. Метрики не заменяют оценку людьми."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import combinations
from typing import Any
from unittest.mock import Mock, patch

from eval.agent.world import USER_ID, FixedClock, World
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import GetRecommendations
from eventmind.application.search.schemas import SearchFilters
from eventmind.application.search.use_cases import NlSearch
from eventmind.domain.events.availability import Availability, WeekAvailability
from eventmind.domain.events.dedup import DedupCandidate, DedupPolicy, judge_duplicate
from eventmind.domain.events.entities import Event
from eventmind.domain.recommender.replacement import replacement_reason
from eventmind.domain.recommender.week import WeekOption, choose_week
from eventmind.domain.recommender.weights import ScoringWeights

NOW = datetime(2030, 3, 1, tzinfo=UTC)
H = timedelta(hours=1)
BASE = Event(
    id=1,
    title="Митап",
    source="fixture",
    description="",
    date="2030-03-02",
    start_at=NOW + 25 * H,
    end_at=NOW + 26 * H,
    topics=["backend"],
    city="moscow",
    format="offline",
    level="middle",
    event_type="meetup",
    quality_score=10,
)


async def retrieval(test: bool) -> dict[str, Any]:
    blocked = "docker" if test else "backend"
    events = [
        replace(BASE, topics=["go", blocked], embedding=[1.0, 0.0]),
        replace(
            BASE,
            id=2,
            topics=["go"] if test else [blocked],
            tech_stack=["Docker"] if test else [],
            embedding=[1.0, 0.1],
        ),
        replace(BASE, id=3, topics=["go"], quality_score=5, embedding=[0.6, 0.4]),
        replace(BASE, id=4, topics=["rust"], quality_score=4),
    ]
    world = World(events, now=NOW)
    if test:
        world.user.embedding = [1.0, 0.0]
        world.user.profile.interests = ["go"]
    world.user.profile.anti_interests = [blocked]
    feed = GetRecommendations(
        world.uow,
        world,
        HybridRanker(),
        world.cache,
        FixedClock(NOW),
        RecommenderConfig(candidate_limit=2, result_limit=2),
        ScoringWeights(),
    )
    with patch.object(world, "generate", wraps=world.generate) as generate:
        items = await feed.execute(USER_ID)
        params = generate.call_args.kwargs
    candidates = [e.id for e in await world.generate(**params)]
    shown = [i.event_id for i in items]
    return {
        "candidates": candidates,
        "recall2": len({3, 4}.intersection(candidates)) / 2,
        "violations": len({1, 2}.intersection(shown)),
        "displayed": sorted(shown),
        "quality_only_recall2": 0.0,
    }


def week(test: bool) -> dict[str, Any]:
    count = 36 if test else 20
    window = WeekAvailability((Availability(NOW, NOW + 6 * H),))
    items = [WeekOption(i, NOW, NOW + H, frozenset(["go"]), 1.0) for i in range(count)]
    items.append(WeekOption(count, NOW + 2 * H, NOW + 3 * H, frozenset(["sql"]), 0.1))
    if test:
        items.append(WeekOption(count + 1, NOW + H, NOW + 2 * H, frozenset(["sql"]), 2.0))
    gap = timedelta(minutes=15)
    plan = choose_week(items, window, now=NOW, budget_minutes=120, break_minutes=15)
    ideal = max(
        len(a.skills | b.skills)
        for a, b in combinations(items, 2)
        if a.end + gap <= b.start or b.end + gap <= a.start
    )
    return {
        "coverage": len(set().union(*(s.skills for s in plan))) / ideal,
        "conflicts": int(len(plan) == 2 and plan[0].end + gap > plan[1].start),
        "best_single": 1 / ideal,
    }


async def search(test: bool) -> dict[str, Any]:
    event = (
        replace(
            BASE,
            city="perm",
            format="online",
            event_type="lecture",
            date="2030-03-03",
            start_at=NOW + 50 * H,
            end_at=NOW + 51 * H,
        )
        if test
        else BASE
    )
    engine = NlSearch(Mock(), World([event], now=NOW), FixedClock(NOW))
    tasks = [
        (SearchFilters(city=event.city, format=event.format), [1]),
        (SearchFilters(date_from=event.date, date_to=event.date), [1]),
        (SearchFilters(city="kazan" if test else "spb"), []),
        (SearchFilters(format="offline" if test else "online"), []),
        (SearchFilters(date_to="2030-03-02" if test else "2030-03-01"), []),
        (SearchFilters(event_type="workshop" if test else "hackathon"), []),
    ]
    found = [[e.id for e in (await engine.search_filters(q)).results] for q, _ in tasks]
    return {
        "success": sum(result == row[1] for result, row in zip(found, tasks, strict=True)),
        "total": len(tasks),
        "violations": sum(bool(x) for x in found[2:]),
        "ids": found,
    }


def replacements() -> dict[str, int]:
    alt = replace(BASE, id=2)
    pairs = {
        "time": replace(alt, start_at=NOW + 28 * H, end_at=NOW + 29 * H),
        "practice": replace(alt, event_type="workshop"),
        "hard": replace(alt, level="beginner"),
        "known": replace(alt, level="advanced"),
        "topic": replace(alt, topics=["frontend"]),
    }
    return {
        "accepted": sum(bool(replacement_reason(BASE, e, r, now=NOW)) for r, e in pairs.items()),
        "rejected": sum(not replacement_reason(BASE, alt, r, now=NOW) for r in pairs),
    }


def duplicates() -> dict[str, Any]:
    cases = [
        ("Go #1", "moscow", 0, True),
        ("Go #2", "moscow", 1, False),
        ("Go #1", "perm", 0, False),
        ("Go #1", "moscow", 7, False),
    ]
    decisions = [
        judge_duplicate(
            title="Go #1",
            city="moscow",
            start_at=NOW,
            policy=DedupPolicy(),
            candidate=DedupCandidate(1, title, "", city, NOW + 24 * days * H, 0.95),
        )
        for title, city, days, _ in cases
    ]
    return {"gold": [gold for *_, gold in cases], "pred": [d == "duplicate" for d in decisions]}


async def audit() -> dict[str, Any]:
    return {
        "retrieval": [await retrieval(t) for t in (False, True)],
        "search": [await search(t) for t in (False, True)],
        "week": [week(t) for t in (False, True)],
        "replacements": replacements(),
        "duplicates": duplicates(),
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(audit()), indent=2))
