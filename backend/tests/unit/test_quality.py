"""Защита условий сравнения без ключей и моделей."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from eval.real import query_prompts
from eval.real.data import DATA_DIR
from eval.real.quality import (
    GROUPS,
    accepted_for_review,
    background,
    check_answers,
    key,
    metrics,
    rank_tasks,
    summarize,
)

from eventmind.application.ports.llm import LLMResult, LLMUsage
from eventmind.domain.recommender.scoring import EventFeatures, UserContext


def test_penalty_never_revives_exclusions_or_weak_matches() -> None:
    events = [
        EventFeatures(1, ["go"], embedding=[1.0, 0.0]),
        EventFeatures(2, embedding=[0.0, 1.0]),
        EventFeatures(3, embedding=[0.8, 0.1]),
    ]
    ctx = UserContext(topic_weights={"go": -6})
    assert rank_tasks(events, {"user": ctx}, {"q": [1.0, 0.0]}, background(events)) == {
        "q/user": [3]
    }


def test_full_reference_even_when_no_hits() -> None:
    targets = {"1-task": set(range(5)), "2-task": set(range(5, 10))}
    table: dict[str, list[int]] = {
        f"{q}/{p}": [] for q in targets for p in ["none", "1-direct", "2-direct"]
    }
    table["1-task/1-direct"] = list(range(5))
    result = metrics(targets, table, "same")
    assert result["ndcg5"] == 0.5
    assert (result["empty"], result["hits"], result["first"]) == (1, 5, 1)
    assert metrics(targets, table, "different")["ndcg5"] == 0
    table["1-task/none"] = [5, 5]
    with pytest.raises(ValueError):
        metrics(targets, table, "new_topic")
    del table["1-task/none"]
    with pytest.raises(ValueError):
        metrics(targets, table, "new_topic")


@pytest.mark.parametrize(("mode", "field", "value"), [
    ("same", "delta", 0.029), ("same", "first", 2),
    ("different", "empty", 1), ("new_topic", "delta", -0.02),
])
def test_review_requires_both_sets_and_all_modes(mode: str, field: str, value: float) -> None:
    data = {
        split: {
            group: {
                "base": {"first": 3, "empty": 0},
                "candidate": {"first": 4, "empty": 0, "delta": 0.04},
            } for group in GROUPS
        } for split in ["2025", "extra"]
    }
    assert accepted_for_review(data, "candidate")
    data["extra"][mode]["candidate"][field] = value
    assert not accepted_for_review(data, "candidate")


async def test_resume_skips_success_and_rejects_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(query_prompts, "TASKS", ["Задача"])
    monkeypatch.setattr(query_prompts.asyncio, "sleep", AsyncMock())
    path = tmp_path / "answers.json"
    ok = LLMResult("Краткое описание", "stub")
    cut = LLMResult("Часть", "stub", LLMUsage(output_tokens=query_prompts.MAX_TOKENS))
    llm = AsyncMock()
    llm.complete.side_effect = [ok, cut, cut, ok]
    with pytest.raises(RuntimeError):
        await query_prompts.collect(llm, "stub", path)
    with pytest.raises(ValueError):
        check_answers(json.loads(path.read_text()))
    await query_prompts.collect(llm, "stub", path)
    data = json.loads(path.read_text())
    check_answers(data)
    assert [row[2] for row in data["attempts"]] == ["ok", "ValueError", "ValueError", "ok"]
    assert llm.complete.await_count == 4
    with pytest.raises(ValueError):
        await query_prompts.collect(llm, "other", path)


def test_published_quality_replays_and_matches_previous_experiment() -> None:
    answers = json.loads((DATA_DIR / "query_prompts.json").read_text(encoding="utf-8"))
    report = json.loads((DATA_DIR / "query_quality.json").read_text(encoding="utf-8"))
    check_answers(answers)
    assert report["answers"] == key(json.dumps(answers, sort_keys=True))
    for k, v in summarize(report).items():
        assert report[k] == v
    for year in ("2024", "2025"):
        prior = json.loads((DATA_DIR / f"highload{year}.json").read_text(encoding="utf-8"))
        sample = report["samples"][year]
        assert prior["meta"] == sample["meta"]
        assert sample["targets"] == {
            k: v for k, v in prior["targets"].items() if k.endswith("-task")
        }
        if year == "2025":
            base = sample["rankings"]["base"]
            for pair, row in prior["pairs"]["separate"].items():
                assert base[pair] == row
                task = pair.split("/")[0]
                assert base[f"{task}/none"] == prior["pairs"]["query"][pair]


def test_task_order_verified_before_writing() -> None:
    from eval.real.data import CorpusEvent
    from eval.real.event_tasks import Batch, Task, unpack

    events = [CorpusEvent(i + 100, "Заголовок", "Описание") for i in range(5)]
    tasks = [Task(number=i, goal=f"Хочу решить задачу {i}") for i in range(5, 0, -1)]
    assert unpack(Batch(tasks=tasks), events)["100"] == "Хочу решить задачу 1"
    with pytest.raises(ValueError, match="нумерация"):
        unpack(Batch(tasks=[tasks[0]] * 5), events)


def test_second_vector_does_not_override_original_filter() -> None:
    events = [
        EventFeatures(1, ["go"], embedding=[1.0, 0.0]),
        EventFeatures(2, embedding=[0.0, 1.0]),
        EventFeatures(3, embedding=[0.8, 0.1]),
        EventFeatures(4, embedding=[0.7, 0.3]),
    ]
    ctx = UserContext(topic_weights={"go": -6})
    goals = {event.id: [1.0, 0.0] for event in events}
    goals[3] = [0.0, 1.0]
    assert rank_tasks(events, {"user": ctx}, {"q": [1.0, 0.0]}, goals=goals) == {
        "q/user": [4, 3]
    }


def test_event_tasks_replay_and_missing_batches() -> None:
    from eval.real.event_tasks import validate

    answers = json.loads((DATA_DIR / "event_tasks.json").read_text(encoding="utf-8"))
    report = json.loads((DATA_DIR / "event_quality.json").read_text(encoding="utf-8"))
    previous = json.loads((DATA_DIR / "query_quality.json").read_text(encoding="utf-8"))
    validate(answers)
    assert report["answers"] == key(json.dumps(answers, sort_keys=True))
    for k, v in summarize(report).items():
        assert report[k] == v
    for name, old in previous["samples"].items():
        assert report["samples"][name]["rankings"]["base"] == old["rankings"]["base"]
    tasks = answers["tasks"]["2025"]
    tasks[next(i for i, t in tasks.items() if t)] = None
    with pytest.raises(ValueError, match="пропуски"):
        validate(answers)
