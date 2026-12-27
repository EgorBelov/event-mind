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


def test_review_integrity_and_grade_metrics(tmp_path) -> None:
    import csv

    import pytest
    from eval.audit.review import evaluate, read, sheet

    report = {
        "questions": ["a", "b"],
        "catalog": {"1": ["X", "one"], "2": ["Y", "two"]},
        "rankings": {"model": [[2, 1], []]},
    }
    path = tmp_path / "review.csv"
    sheet(report, path, 1)
    with pytest.raises(ValueError):
        read(report, path)
    rows = list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines(), delimiter=";"))
    for row in rows[1:]:
        row[3] = "3" if row[0] == "a" and row[1] == "X" else "0"
    with path.open("w") as stream:
        csv.writer(stream, delimiter=";").writerows(rows)
    result = evaluate(report, read(report, path))["model"]
    assert result["ndcg5_recall5_first"] == pytest.approx([0.63093, 1, 0], abs=0.00001)
    assert result["correct_empty"] == 1
    for invalid in [rows[:-1], [*rows, rows[-1]]]:
        with path.open("w") as stream:
            csv.writer(stream, delimiter=";").writerows(invalid)
        with pytest.raises(ValueError):
            read(report, path)


async def test_replay_audit() -> None:
    import json

    from eval.audit.collect import CASES
    from eval.audit.metrics import score
    from eval.audit.replay import replay
    from eval.audit.scenarios import audit

    root = CASES.parent
    assert await replay() == json.loads((root / "replay.json").read_text())
    assert await audit() == json.loads((root / "after.json").read_text())
    for name, result in json.loads((root / "fields.json").read_text()).items():
        variant = name.endswith("_year")
        assert score(root / (name.removesuffix("_year") + ".json"), check_year=variant) == result


def test_sparse_feeds_keep_available_links_and_fair_order() -> None:
    from eval.audit.sources import check, rss

    result = check()
    assert result["habr"] == [1152, 1154, 1168]
    assert result["dev"] == [1, 2, 3, 4]
    assert sorted(result["test"]) == list(range(5, 12))
    assert result["balanced"] == [1, 2, 4, 5]
    assert rss([[1, 2, 3], [3, 4]], 4) == [1, 2, 3, 4]
    assert not rss([[1]], 0)
