from eventmind.domain.recommender.user_model import UserProfile


def test_only_complete_change_can_replace_the_shortlist() -> None:
    from dataclasses import replace

    from eval.feed.change_check import pools

    old = UserProfile(1, interests=["qa"], goals=["Проверять программы"])
    for current in (
        old,
        replace(old, interests=["databases"]),
        replace(old, goals=["Другая цель"]),
        replace(old, interests=["testing"], goals=["Другая цель"]),
        replace(old, interests=["databases"], goals=[*old.goals, "Другая цель"]),
    ):
        assert all(pool == [1, 2] for pool in pools(old, current, [1, 2], [3, 4]).values())
    changed = replace(old, interests=["databases"], goals=["Другая цель"])
    assert pools(old, changed, [1, 2], [2, 3])["alternate"] == [2, 1, 3]


def test_goal_breaks_only_ties_between_accepted_events() -> None:
    from eval.feed.change_check import replay
    from eval.feed.request_check import grade

    labels = [2, 1, 3, 0, 3]
    saved = {
        "fallback": False,
        "pool": [0, 1, 2, 3, 4],
        "votes": {"1": 2, "2": 1, "3": 3, "4": 2, "5": 2},
        "scores": {"flash": grade([2, 0, 3, 4], labels, set())},
    }
    scores = replay(saved, [1, 4], labels, set())
    assert scores["tie"]["top"] == [2, 4, 0, 3]
    assert replay(saved, saved["pool"], labels, set())["tie"] == scores["flash"]
