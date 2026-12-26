from eventmind.domain.recommender.candidates import merge_candidates


def test_sources_share_budget_and_overlaps_do_not_waste_slots() -> None:
    primary = list(range(20))
    ids = merge_candidates(primary, [25, 26, 27], [28, 29], limit=10)
    assert len(set(ids)) == len(ids) == 10
    assert {25, 26, 28} <= set(ids)
    assert len(set(ids) & set(primary)) == 7
    assert merge_candidates(primary, [0, 1], [1], limit=10) == primary[:10]


def test_empty_sources_release_their_budget() -> None:
    assert merge_candidates([], [], [1, 2, 3], limit=2) == [1, 2]
    assert merge_candidates([7], [5], [6], limit=2) == [5, 7]
    assert merge_candidates([7], [], [], limit=0) == []
    assert merge_candidates([7], [], [6], limit=5) == [7, 6]
