from eval.audit.controls import calendar, editions
from eval.audit.scenarios import duplicates


def test_source_year_and_numbered_editions() -> None:
    assert all(calendar()) and all(editions())
    assert duplicates()["pred"] == duplicates()["gold"]


async def test_exclusions_preserve_eligible_candidates() -> None:
    from eval.audit.scenarios import retrieval

    for test in (False, True):
        result = await retrieval(test)
        assert result["recall2"] == 1 and not result["violations"]


async def test_search_does_not_remove_hard_constraints() -> None:
    from eval.audit.scenarios import search

    for test in (False, True):
        result = await search(test)
        assert not result["violations"] and result["success"] == result["total"]


def test_week_preserves_rare_goals_beyond_twenty() -> None:
    from eval.audit.scenarios import week

    for test in (False, True):
        result = week(test)
        assert not result["conflicts"] and result["coverage"] == 1
