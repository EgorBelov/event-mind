from datetime import timedelta

from eval.agent.world import World
from eval.feed.compare import NOW, Local
from eval.fusion.replay import check
from eval.fusion.report import load, report
from eval.fusion.run import evaluate, fuse

from eventmind.application.recommender.meaning import Meaning
from eventmind.domain.events.availability import Availability
from eventmind.domain.events.entities import Event


def test_fusion_ties_overlap_and_budget():
    assert fuse([7, 3, 7], [3, 7], 2) == [7, 3]
    assert fuse([2, 4, 8], [6, 4, 2], 1) == [2]
    assert fuse([1], [], 10) == [1]
    assert fuse([], [], 1) == []
    assert fuse([1], [1], 0) == []


def test_scores_and_source_lists_replay_offline():
    assert report() == load("report")
    old = load("older")
    assert check(old["rankings"]) == old["summary"]
    for row in load("rankings") + old["rankings"]:
        for k, r in row["retrieval"].items():
            assert fuse(r["current"], r["semantic"], int(k)) == r["merged"]


async def test_both_channels_filter_before_fusion():
    hour = timedelta(hours=1)
    events = []
    for i in range(1, 10):
        v = [1.0, i / 10]
        meaning = Meaning(
            encoder=Local.model_version,
            original="Доклад",
            subjects=[],
            context=[],
            technologies=[],
            nearest=[],
            raw_vector=v,
            subject_vectors=[],
            branch_vectors=[],
        )
        events.append(
            Event(
                id=i,
                title=str(i),
                source="test",
                format="online",
                city="any",
                level="any",
                date="",
                description="",
                embedding=v,
                meaning=meaning.model_dump(),
                start_at=NOW + hour,
                end_at=NOW + 2 * hour,
            )
        )
    world = World(events, now=NOW)
    world.user.embedding = [1.0, 0.0]
    world.user.profile.anti_interests = ["excluded"]
    world.events[1].topics = ["excluded"]
    world.events[2].tech_stack = ["Excluded"]
    world.user.interactions = [(3, "hide"), (4, "save")]
    world.events[5].end_at = NOW + 3 * hour
    world.events[6].start_at = NOW - 3 * hour
    world.events[6].end_at = NOW - 2 * hour
    world.events[7].date_only = True
    row = await evaluate(world, Availability(NOW, NOW + 2 * hour))
    for stage in row["retrieval"].values():
        assert all(set(ids) == {7, 8} for ids in stage.values())
    assert all(set(ids) <= {7, 8} for ids in row["results"].values())
    row = await evaluate(world, Availability(NOW, NOW + hour))
    assert not any(row["results"].values())


def test_lost_slots_count_only_once():
    for result in (load("report")["median"], load("older")["summary"]):
        for row in result["slots"]:
            assert sum(row[k] for k in ("retrieval", "order", "gate", "kept")) == 5
            grades = result["ranking"]["H5"]["profiles"][row["profile"]]["grades"]
            assert row["kept"] == sum(g >= 2 for g in grades)
