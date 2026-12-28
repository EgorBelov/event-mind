"""Дешёвые локальные проверки Q2I, без отправки анонсов."""

import asyncio
import copy
import json

import pytest
from eval.transfer.confirm import stability
from eval.transfer.iterate import measure
from eval.transfer.live import cases
from eval.transfer.optimizer import BASE, control, floor, guard, locked, reject
from eval.transfer.search_io import HOME, Journal, Pause, append, ceiling, flatten, response_type


def test_flatten_keeps_multiple_results_and_preserves_input():
    item = {
        "answer": {
            "goal": "Занятия",
            "topics": [{"quote": str(i), "code": str(i), "outcome": "урок"} for i in range(4)],
            "tech_stack": ["Example"],
        }
    }
    answer = flatten(item)["answer"]
    assert answer["topics"] == answer["topic_evidence"] == ["0", "1", "2", "3"]
    assert answer["tech_stack"] == ["Example"]
    assert "goal" in item["answer"]
    assert flatten({"answer": None})["answer"] is None
    assert (
        next(iter(response_type({**BASE, "analysis_field": "Краткое описание"}).model_fields))
        == "interpretation"
    )


def test_ledger_no_resend_even_without_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = tmp_path / "calls.jsonl"
    r = cases("transfer")[0]
    key = f"version/0/{r['id']}"
    append(path, {"key": key})
    with pytest.raises(Pause):
        Journal(home=tmp_path)
    completed = {"key": key, "status": "ok", "tokens": [50, 100], "answer": {}}
    append(path, completed)
    journal = Journal(home=tmp_path)
    assert asyncio.run(journal.run("version", BASE, [r])) == [completed]
    assert journal.count == 1
    assert len(path.read_text().splitlines()) == 2
    assert ceiling([completed]) == 0.0009
    assert ceiling([{"tokens": [None, None]}]) >= 0.04
    locked(tmp_path / "input.json", BASE)
    with pytest.raises(Pause):
        locked(tmp_path / "input.json", {"prompt": "другой"})


def test_full_criteria_and_regressions():
    report = json.loads((HOME / "D2-metrics.json").read_text())
    trial = copy.deepcopy(report)
    for group in ("all", "synthetic", "public"):
        for m in ("precision", "recall", "f1"):
            trial[group][m] = 0.80
    assert not floor(trial)
    assert "f1" in reject(trial, report)
    trial["public"]["precision"] = 0.7999
    assert floor(trial) == ["public/precision"]
    trial["checks"]["false_events"] = ["one"]
    trial["checks"]["tech"]["recall"] -= 0.02
    assert {"false_events", "tech/recall"} <= set(guard(trial, report))


def test_stability_counts_failures_even_in_both_runs():
    rows = cases("transfer")
    trial = control("transfer", 0)
    assert set(stability(rows, [trial, trial]).values()) == {1.0}
    bad = [{**a, "answer": None} for a in trial]
    assert set(stability(rows, [bad, bad]).values()) == {0.0}


def test_replay_search_and_historical_control():
    rows = cases("transfer") + cases("independent")
    baseline = control("transfer", 0) + control("independent", 0)
    assert measure(rows, baseline) == json.loads((HOME / "D2-metrics.json").read_text())
    records = [json.loads(line) for line in (HOME / "calls.jsonl").read_text().splitlines()]
    saved = {r["key"]: r for r in records if "status" in r}
    assert len(saved) == sum("status" in r for r in records)
    for path in HOME.glob("*-metrics.json"):
        name = path.stem.removesuffix("-metrics")
        if name == "D2":
            continue
        runs = [flatten(saved[f"{name}/0/{r['id']}"]) for r in rows]
        expected = json.loads(path.read_text())
        if expected["all"]["n"] == len(rows):
            assert measure(rows, runs) == expected


def test_reserve_is_locked_after_development_and_retired_on_failure(tmp_path, monkeypatch):
    from eval.transfer import confirm

    monkeypatch.setattr(confirm, "HOME", tmp_path)
    monkeypatch.setattr(confirm, "ROOT", tmp_path)
    datasets = {"transfer": cases("transfer")}
    failed = True

    async def fake_check(j, name, spec, split, rows, fresh):
        if fresh:
            assert (tmp_path / f"{name}-frozen.json").exists()
        return {"reasons": ["below"] if failed or fresh else []}

    monkeypatch.setattr(confirm, "check", fake_check)

    def run(name):
        return asyncio.run(confirm.confirm(None, name, BASE, datasets))

    assert run("bad")["result"] == "dev_failed"
    assert not (tmp_path / "bad-frozen.json").exists()
    failed = False
    data = [{"id": "fresh", "url": "", "text": "отдельный материал"}]
    locked(tmp_path / "reserve.json", data)
    assert run("candidate")["result"] == "validation_failed"
    assert datasets["reserve"] == data
    with pytest.raises(Pause, match="новый"):
        run("next")


def test_reserve_covers_delayed_debits():
    from eval.transfer.search_io import reserved

    calls = [{"tokens": [1000, 1000]}] * 20
    history = [{"count": i, "delta": i / 100, "charged": 0.5 + i / 100} for i in range(0, 20, 2)]
    assert reserved(history[:2], calls) == 0.52
    assert reserved(history, calls) == pytest.approx(0.68 + 0.10)
    assert reserved(history + [history[-1]] * 10, calls) == pytest.approx(0.68 + 0.10)


def test_scope_and_catalog_ablation_preserve_original():
    from eval.transfer.optimizer import anchors

    original = BASE.copy()
    options = anchors(BASE)
    assert len({v["prompt"] for v in options}) == 3
    for v in options:
        assert v["shape"] == BASE["shape"]
    assert original == BASE
    for scale in ("subject", "scope", "lesson"):
        schema = response_type({**BASE, "scale": scale}).model_json_schema()
        fields = list(schema["properties"])
        assert fields.index("subjects") + 1 == fields.index("topics")
        assert "maxItems" not in schema["properties"]["topics"]


def test_external_diagnostic_includes_every_response():
    from eval.transfer.live import ROOT

    rows = json.loads((ROOT / "external.json").read_text())
    assert len(rows) == 20 and sum(bool(r["url"]) for r in rows) == 10
    records = [json.loads(line) for line in (HOME / "calls.jsonl").read_text().splitlines()]
    saved = {r["key"]: r for r in records if "status" in r}
    external = json.loads((HOME / "external-report.json").read_text())
    for name, version in [("candidate", "v0066"), ("D2", "D2")]:
        passes = []
        for i in [0, 1]:
            runs = [flatten(saved[f"{version}/{i}/{r['id']}"]) for r in rows]
            passes.append(runs)
            assert measure(rows, runs) == external["metrics"][i][name]
        if name == "candidate":
            assert stability(rows, passes) == external["stability"]
    assert external["reasons"]
