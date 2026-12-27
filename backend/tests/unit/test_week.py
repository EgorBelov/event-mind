"""Пригодность расписания, вклад цели и влияние семантической близости."""
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest
from eval.agent.world import USER_ID, FixedClock, World

from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.week import PreviewWeek
from eventmind.domain.events.availability import Availability, WeekAvailability
from eventmind.domain.events.entities import Event
from eventmind.domain.events.labels import skill_code
from eventmind.domain.recommender.week import WeekOption, choose_week
from eventmind.domain.recommender.weights import ScoringWeights

NOW = datetime(2030, 4, 2, 12, tzinfo=UTC)
HOUR = timedelta(hours=1)
A = WeekOption(1, NOW, NOW + HOUR, frozenset(["python"]), 1, 1)
B = WeekOption(2, NOW + HOUR, NOW + 2 * HOUR, frozenset(["redis"]), 2, 2)
OPEN = WeekAvailability((Availability(NOW, NOW + 4 * HOUR),))


def pick(*options: WeekOption, budget: int = 120, gap: int = 0) -> list[int]:
    plan = choose_week(list(options), OPEN, now=NOW, budget_minutes=budget, break_minutes=gap)
    return [step.event_id for step in plan]


def test_coverage_then_fewer_steps_then_score_and_stable_id() -> None:
    assert pick(B, A) == [1, 2]
    both = replace(A, event_id=3, skills=A.skills | B.skills, score=0.1)
    assert pick(A, B, both) == [3]
    assert pick(A, replace(B, skills=A.skills)) == [2]
    assert pick(replace(A, event_id=8), A) == [1]
    assert pick(replace(A, skills=frozenset())) == []


def test_time_budget_overlap_break_and_mixed_offsets() -> None:
    assert pick(A, B, budget=119) == [2]
    assert pick(A, B, budget=59) == []
    assert pick(A, B, gap=1) == [2]
    assert pick(A, replace(B, start=B.start - timedelta(seconds=1)), budget=150) == [2]
    moved = replace(B, start=B.start + timedelta(minutes=15), end=B.end + timedelta(minutes=15))
    assert pick(A, moved, gap=15) == [1, 2]
    assert pick(A, moved, gap=16) == [2]
    east = timezone(timedelta(hours=7))
    assert pick(A, replace(B, start=NOW.astimezone(east), end=B.end), budget=180) == [2]
    assert pick(replace(A, start=NOW - timedelta(seconds=1))) == []
    assert pick(replace(B, end=NOW + 5 * HOUR), budget=300) == []


def test_dont_reverse_difficulty_on_shared_skill() -> None:
    advanced = replace(A, skills=frozenset(["python", "redis"]), level=3)
    basic = replace(B, skills=frozenset(["go", "redis"]), level=1)
    assert pick(advanced, basic) == [2]
    assert pick(replace(advanced, level=1), basic) == [1, 2]


def test_no_bridging_periods_or_planning_beyond_seven_days() -> None:
    later = NOW + timedelta(days=6)
    week = WeekAvailability((Availability(NOW, A.end), Availability(later, later + HOUR)))
    assert not week.fits(NOW, later, now=NOW, date_only=False)
    assert not week.fits(NOW, None, now=NOW, date_only=False)
    assert not week.fits(NOW, A.end, now=NOW, date_only=True)
    with pytest.raises(ValueError):
        WeekAvailability((Availability(NOW, NOW + timedelta(days=7)),))
    with pytest.raises(ValueError):
        WeekAvailability(())


def test_localized_labels_and_aliases_count_once() -> None:
    for label, code in [("Базы данных", "databases"), ("k8s", "kubernetes"), ("golang", "go")]:
        assert skill_code(label) == skill_code(code)


def setup_week() -> tuple[World, PreviewWeek]:
    first = Event(
        id=1, title="Встреча", source="fixture", date="", description="", format="online",
        level="middle", city="any", topics=["backend"], tech_stack=["Python"],
        start_at=A.start, end_at=A.end, embedding=[1.0, 0.0],
    )
    second = replace(first, id=2, embedding=[0.0, 1.0])
    world = World([first, second], now=NOW)
    preview = PreviewWeek(
        world.uow, world, HybridRanker(), FixedClock(NOW), RecommenderConfig(), ScoringWeights()
    )
    return world, preview


async def test_vectors_break_tie_without_learning() -> None:
    world, preview = setup_week()
    for vector, expected in [([1.0, 0.0], 1), ([0.0, 1.0], 2), (None, 1)]:
        world.user.embedding = vector
        plan = await preview.execute(
            USER_ID, OPEN, skills=["Серверная разработка"], budget_minutes=60, break_minutes=0
        )
        assert [step.event.id for step in plan.steps] == [expected]
        assert "Серверная разработка" in plan.steps[0].reason
    assert not world.user.stats and not world.user.interactions and not world.cache.data


async def test_inferred_skills_known_stack_overrides_and_exclusions() -> None:
    world, preview = setup_week()
    profile = world.user.profile
    profile.skill_gaps = ["python"]
    profile.goals = ["Изучить Python"]

    async def ids(*skills: str) -> list[int | None]:
        result = await preview.execute(
            USER_ID, OPEN, skills=list(skills), budget_minutes=60, break_minutes=0
        )
        return [s.event.id for s in result.steps]

    assert await ids() == [1]
    profile.stack = ["Python"]
    assert await ids() == []
    assert await ids("Python") == [1]
    profile.anti_interests = ["backend"]
    assert await ids("Python") == []
    assert profile.skill_gaps == ["python"] and profile.stack == ["Python"]


async def test_no_matching_event_when_profile_has_no_goal_or_program_is_missing() -> None:
    world, preview = setup_week()
    world.user.profile.skill_gaps = ["python"]
    result = await preview.execute(USER_ID, OPEN, skills=[], budget_minutes=120, break_minutes=0)
    assert not result.steps and "Укажите темы" in result.detail
    world.events[1].end_at = None
    world.events[2].date_only = True
    result = await preview.execute(
        USER_ID, OPEN, skills=["python"], budget_minutes=120, break_minutes=0
    )
    assert not result.steps and "точным расписанием" in result.detail
