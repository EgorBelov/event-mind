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


def test_absence_only_removes_and_keeps_missed_candidates_visible_in_report() -> None:
    from eval.feed.absence import compare, totals

    labels = [1, 0, 0, 0, 0, 2, 3]
    arm = compare(list(range(6)), {i: float(i) for i in range(6)}, labels)
    assert arm["control"]["available_hits"] == 1
    assert arm["control"]["recall"] == 0
    assert arm["filtered"]["top"] == [1, 2, 3, 4, 5]
    assert totals([arm["filtered"]])["max_recall"] == 0.5


def test_absence_reports_reproduce_votes_and_pair_decisions() -> None:
    from statistics import median

    from eval.feed.absence import compare
    from eval.feed.absence_labels import LABELS, QUESTIONS

    archive = json.loads(LABELS.read_text())
    assert [r["phrase"] for r in archive["filters"]] == QUESTIONS
    for name, refs in (("new", archive["votes"]),
                       ("original", json.loads((ROOT / "machine.json").read_text()))):
        report = json.loads((ROOT / f"absence_{name}.json").read_text())
        assert len(refs) == 50 and len(report) == len(refs[0]["labels"])
        for i, row in enumerate(report):
            labels = [r["labels"][i] for r in refs]
            assert labels == [median(r["votes"][i]) for r in refs]
            scores = {int(k): v for k, v in row["scores"].items()}
            for arm in row["arms"].values():
                assert compare(arm["ids"], scores, labels) == arm
