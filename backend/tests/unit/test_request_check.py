"""Регрессии проверки поиска и разовых запросов без модели и частного архива."""
import json

from eval.feed.collect import ROOT
from eval.feed.request_check import grade, summary
from eval.feed.request_labels import ANSWERS, PHRASES, QUERIES


def test_grades_keep_short_empty_and_forbidden_cases_distinct() -> None:
    miss = grade([0], [1, 3], {1})
    assert not miss["solved"] and miss["n"] == 0
    hit = grade([1], [1, 3], set())
    assert hit["solved"] and hit["precision"] == 0.2
    forbidden = grade([0, 1, 2, 3, 4, 5], [2] * 6, {5})
    assert forbidden["violations"] == [5]
    assert summary([hit, miss, forbidden]) == {
        "groups": [1, 1, 1], "precision": 1, "recall": 1, "empty": 0,
        "solved": 2, "violations": 1,
    }


def test_archived_search_and_task_runs() -> None:
    assert [r["phrase"] for r in json.loads(ANSWERS.read_text())] == QUERIES
    report = json.loads((ROOT / "request_after.json").read_text())
    for name, rows in report.items():
        assert len(rows) == (len(QUERIES) - len(PHRASES) if name == "constraints" else len(PHRASES))
        assert not summary(rows)["violations"]
    assert all(not r["missing"] and r["ordered"] is not False for r in report["constraints"])
    for cold, new in zip(report["cold"], report["new"], strict=True):
        assert cold["top"] == new["top"]
