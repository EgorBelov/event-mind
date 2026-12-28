"""Регрессии протокола переноса. Без запросов в сеть."""

import csv
import json
from pathlib import Path

import pytest
from eval.topics.live import SPLITS, dataset
from eval.transfer.blind import prepare
from eval.transfer.live import ROOT, TRIAL, cases, messages, metadata, schedule
from eval.transfer.score import checked, evaluate, failures, predict, supported


def test_transfer_does_not_repeat_q1_or_q2_inputs() -> None:
    old = [r for s in SPLITS for r in json.loads(dataset(s).read_text())[s]]
    audit = json.loads((ROOT.parent / "audit" / "cases.json").read_text())
    for batch in audit.values():
        for key, title, text, url, _ in batch["events"]:
            old.append({"id": key, "title": title, "text": text, "url": url})
    rows = cases("transfer")
    assert len(rows) == 24
    assert sum(bool(r["url"]) for r in rows) == 12
    for field in ("title", "text", "url", "id"):
        before = {r[field].strip().casefold() for r in old}
        now = [r[field].strip().casefold() for r in rows if r[field]]
        assert len(now) == len(set(now))
        assert not before.intersection(now)


def test_paired_protocol_is_blind_and_complete() -> None:
    plan = schedule("transfer")
    assert len(plan) == len(set(plan)) == 96
    assert "topic_evidence" in TRIAL
    for row in cases("transfer"):
        changed = {
            **row,
            "id": "ignored",
            "topics": ["hidden"],
            "tech": ["hidden"],
            "format": "hidden",
            "groups": ["hidden"],
            "date": "hidden",
        }
        for arm in ("trial", "base"):
            assert messages(row, arm) == messages(changed, arm)
            for repeat in range(2):
                assert f'{row["id"]}/{arm}/{repeat}' in plan
        assert messages(row, "base")[1] == messages(row, "trial")[1]


def test_both_raters_see_all_sources_without_a_key(tmp_path: Path) -> None:
    prepare(tmp_path)
    orders = []
    for who in ("A", "B"):
        with (tmp_path / f"topics-{who}.csv").open(encoding="utf-8-sig", newline="") as f:
            items = list(csv.reader(f, delimiter=";"))[1:]
        assert all(not any(row[3:]) for row in items)
        assert sorted((r[1], r[2]) for r in items) == sorted(
            (r["title"], r["text"]) for r in cases("transfer")
        )
        orders.append([r[1] for r in items])
    assert orders[0] != orders[1]
    with pytest.raises(FileExistsError):
        prepare(tmp_path)


def test_evidence_has_to_be_in_the_text_and_at_the_right_position() -> None:
    row = {"title": "Доклад", "text": "Предмет первый. Второе занятие.", "url": "ссылка"}
    raw = {
        "topics": ["first", "second", "third", "extra", "unknown"],
        "topic_evidence": ["Предмет первый", "пересказ", "ссылка", "  "],
        "event_type": "lecture",
    }
    assert supported(row, raw) == (["first"], [1, 2, 3, 4])
    assert predict(row, raw, "evidence")["topics"] == ["first"]
    assert predict(row, raw, "prompt")["topics"] == raw["topics"]
    raw["topic_evidence"] = []
    assert not predict(row, raw, "evidence")["is_event"]


def test_double_failure_cannot_pass_even_when_predictions_are_identical() -> None:
    data = {
        "meta": dict(metadata("transfer"), model="GigaChat/GigaChat-4-708B-A41"),
        "attempts": [
            {"id": uid, "answer": None, "status": "Timeout", "seconds": 1.0, "tokens": [None, None]}
            for uid in schedule("transfer")
            for _ in range(2)
        ],
    }
    result = evaluate("transfer", data)
    assert result["evidence"]["main"]["all"]["recall"] == 0
    assert result["evidence"]["main"]["checks"]["unknown_usage"] == 48
    assert result["evidence"]["stability"]["same"] == 0
    assert "transfer/stability" in failures({"transfer": result}, "evidence", 0.85)
    data["attempts"] = data["attempts"][2:]
    with pytest.raises(ValueError, match="Неполный"):
        checked("transfer", data)


def test_cannot_mix_data_or_retry_a_success() -> None:
    data = json.loads((ROOT / "dev.json").read_text())
    data["attempts"].append(data["attempts"][0])
    with pytest.raises(ValueError, match=data["attempts"][0]["id"]):
        checked("dev", data)
    data["meta"]["data"] = "other"
    with pytest.raises(ValueError, match="условия"):
        checked("dev", data)


def test_rate_limit_uses_only_numeric_wait() -> None:
    from types import SimpleNamespace

    from eval.transfer.live import retry_after

    class Busy(Exception):
        response = SimpleNamespace(headers={"retry-after": "77"})

    exc = Busy()
    assert retry_after(exc) == 77
    exc.response.headers["retry-after"] = "text"
    assert retry_after(exc) == 0
    assert retry_after(ValueError()) == 0


def test_observations_do_not_count_retries_as_examples() -> None:
    from eval.topics.metrics import topics
    from eval.transfer.diagnostics import cost, interval

    rows = [{"id": "a", "topics": ["target"]}]
    good = topics(rows, {"a": ["target"]})
    bad = topics(rows, {"a": []})
    assert interval(rows, bad, good) == [1.0, 1.0]
    assert interval(rows, good, bad) == [-1.0, -1.0]
    usage = cost(
        [
            {"status": "RateLimitError", "tokens": [None, None], "seconds": 1.0},
            {"status": "ok", "tokens": [4, 5], "seconds": 3.0},
        ]
    )
    assert usage["tokens"] == [4, 5] and usage["missing_usage"] == 1
    assert usage["p50"] == 2 and usage["p95"] == 3


def test_partial_campaign_reports_coverage_without_grading() -> None:
    from eval.transfer.progress import coverage

    keys = schedule("transfer")
    attempts = [{"id": key, "status": "ok", "tokens": [5, 7], "seconds": 1.0} for key in keys[:2]]
    attempts.extend(
        {"id": keys[2], "status": "Timeout", "tokens": [None, None], "seconds": 5.0}
        for _ in range(2)
    )
    data = {
        "meta": dict(metadata("transfer"), model="GigaChat/GigaChat-4-708B-A41"),
        "attempts": attempts,
    }
    counts = coverage(data)
    assert counts["planned"] == 96
    assert counts["complete_pairs"] == 1
    assert counts["answered"] == 2
    assert counts["exhausted"] == [keys[2]]
    assert counts["unattempted"] == 93
    with pytest.raises(ValueError, match="Неполный"):
        evaluate("transfer", data)


def test_recall_ceiling_counts_all_lost_topics_without_reading_predictions() -> None:
    from eval.transfer.progress import coverage

    rows = cases("transfer")
    multi = next(r for r in rows if r["url"] and len(r["topics"]) > 1)
    data = {
        "meta": dict(metadata("transfer"), model="GigaChat/GigaChat-4-708B-A41"),
        "attempts": [
            {
                "id": f"{multi['id']}/trial/0",
                "status": "Timeout",
                "seconds": 5.0,
                "tokens": [None, None],
            }
        ]
        * 2,
    }
    bounds = coverage(data)["recall_ceiling"]
    assert bounds["trial/0/public"] == {"expected": 11, "lost": 2, "max_recall": 0.8182}
    assert bounds["trial/1/public"]["max_recall"] == 1.0
    assert bounds["base/0/public"]["max_recall"] == 1.0
    data["attempts"].pop()
    assert coverage(data)["recall_ceiling"]["trial/0/public"]["max_recall"] == 1.0
