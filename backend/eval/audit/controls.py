"""Дополнительные контрольные примеры для причин потерь, найденных на Q1."""

import json
from datetime import timedelta
from itertools import combinations
from random import Random
from time import perf_counter
from typing import Any

from eval.audit.scenarios import NOW
from eventmind.application.ingestion.normalizer import postprocess
from eventmind.application.ingestion.schemas import NormalizedEvent
from eventmind.domain.events.availability import Availability, WeekAvailability
from eventmind.domain.events.dedup import DedupCandidate, DedupPolicy, judge_duplicate
from eventmind.domain.recommender.week import WeekOption, choose_week


def calendar() -> list[bool]:
    return [
        postprocess(NormalizedEvent(date=output), source=source).date == expected
        for output, source, expected in [
            ("2028-07-12", "Митап 12 июля", ""),
            ("2026-03-15", "15.03.2027", ""),
            ("2030-10-17", "17 октября 2030 года", "2030-10-17"),
            ("2027-01-08", "2027-01-08", "2027-01-08"),
            ("2024-01-01", "новости 120241", ""),
        ]
    ]


def editions() -> list[bool]:
    return [
        (
            judge_duplicate(
                title=title,
                city="perm",
                start_at=NOW,
                policy=DedupPolicy(),
                candidate=DedupCandidate(7, other, "", "perm", NOW, similarity),
            )
            == "duplicate"
        )
        == gold
        for title, other, similarity, gold in [
            ("Python № 17", "Python #18", 0.99, False),
            ("DevOps #03", "DevOps №3", 0.94, True),
            ("Java #9", "Java", 0.98, True),
            ("Митап по базам данных #2", "Митап по базам данных #3", 0.89, False),
            ("Данные #4", "Данные #4", 0.96, True),
        ]
    ]


def schedules(seed: int) -> dict[str, Any]:
    rng = Random(seed)
    window = WeekAvailability((Availability(NOW, NOW + timedelta(days=5)),))
    ratios = []
    violations = 0
    durations = []
    for _ in range(100):
        options = []
        for i in range(100):
            start = NOW + timedelta(minutes=15 * rng.randrange(400))
            skills = frozenset({"sql" if i < 95 else rng.choice(["python", "go"])})
            options.append(WeekOption(i, start, start + timedelta(minutes=60), skills, 100 - i))
        gap = rng.choice([0, 15, 30])
        budget = rng.choice([90, 120, 180])
        t0 = perf_counter()
        plan = choose_week(options, window, now=NOW, budget_minutes=budget, break_minutes=gap)
        durations.append((perf_counter() - t0) * 1000)
        separation = timedelta(minutes=60 + gap)
        ideal = 1
        if budget >= 120 and any(
            x.skills != y.skills and abs(y.start - x.start) >= separation
            for x, y in combinations(options, 2)
        ):
            ideal = 2
        violations += int(
            60 * len(plan) > budget
            or (len(plan) == 2 and plan[1].start - plan[0].start < separation)
        )
        ratios.append(len({s for item in plan for s in item.skills}) / ideal)
    return {
        "mean": sum(ratios) / len(ratios),
        "violations": violations,
        "p95_ms": round(sorted(durations)[94], 4),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "calendar": calendar(),
                "editions": editions(),
                "week": [schedules(s) for s in (193, 704)],
            },
            indent=2,
        )
    )
