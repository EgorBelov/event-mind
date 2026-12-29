"""Два этапа Q2I. Только локальные данные, без обращений к поставщику."""

import json
from pathlib import Path

import pytest
from eval.transfer import semantic_loop as loop
from eval.transfer.live import ROOT, cases
from eval.transfer.search_io import Pause
from eval.transfer.semantic_io import DIR, HOLD, Session, cost, rate
from eval.transfer.semantic_report import ledger
from eval.transfer.semantic_score import evaluate, matches
from eval.transfer.semantic_steps import BASE, clean, mapped, run, shape


def test_grounding_and_links():
    row = {"text": "Это цитата.", "title": "Анонс"}
    unit = {"subject": "вопрос", "outcome": "результат", "quote": "цитата"}
    a = clean(row, {"units": [unit, {**unit, "quote": "нет в тексте"}, {**unit, "quote": " "}]})
    assert a["units"] == [unit]
    assert mapped(
        a, {"topics": [{"unit": 1, "code": "bad"}, {"unit": 0, "code": "new_field"}]}
    ) == {"topics": ["new_field"], "topic_evidence": ["цитата"]}


def test_one_to_one():
    pairs = [{"left": i, "right": j} for i, j in [(0, 0), (0, 1), (1, 0), (1, 0)]]
    assert matches(["a", "b"], ["x", "y"], {"pairs": pairs}) == 2
    assert matches(["a"], ["x", "y"], {"pairs": pairs[:2]}) == 1
    with pytest.raises(Pause):
        matches([], [], {"pairs": pairs})


def test_separate_contracts():
    for mode in ("", "curriculum", "program"):
        fields = shape("extract", "", mode).model_fields
        assert "topics" not in fields and "units" in fields
    for mode in ("", "hierarchy", "contract"):
        assert set(shape("map", "", mode).model_fields) == {"topics"}


def test_tariff_and_unknown():
    assert rate(12) == 1 and rate(6) == 2
    assert cost({"tokens": [10, 20]}, 1) == 90
    assert cost({"tokens": [None, 20]}) == HOLD


def test_prior_frozen():
    rows = loop.load(ROOT / "external.json") + [
        r for s in ("transfer", "independent", "dev") for r in cases(s)
    ]
    refs = loop.load(DIR / "meaning.json")
    assert set(refs) == {r["id"] for r in rows}
    assert len(rows) == len(refs) == 92
    assert all(bool(r["topics"]) == bool(refs[r["id"]]) for r in rows)


async def test_seal_before_access(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(loop, "DIR", tmp_path)
    with pytest.raises(Pause, match="фиксации"):
        await loop.sealed(None, "x", "reserve", {})


async def test_replay(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")

    async def forbidden(*args, **kwargs):
        pytest.fail("Повторная отправка")

    monkeypatch.setattr(Session, "call", forbidden)
    j = object.__new__(Session)
    j.done = {
        a["key"]: a
        for a in map(json.loads, (DIR / "calls.jsonl").read_text().splitlines())
        if "status" in a
    }
    rows = loop.load(ROOT / "external.json")
    refs = loop.load(DIR / "meaning.json")
    runs = [await run(j, rows, refs, BASE, n) for n in (0, 1)]
    report = await evaluate(j, rows, refs, runs)
    assert report == loop.load(DIR / "s0000-external.json")
    assert report["reasons"] and not loop.better(report, report)


def test_repeated_intent(tmp_path: Path):
    (tmp_path / "calls.jsonl").write_text('{"key":"a"}\n' * 2)
    with pytest.raises(ValueError, match="Повторная"):
        ledger(tmp_path)


async def test_reserve_before_dispatch(monkeypatch):
    from eval.transfer.semantic_io import CAP

    j = object.__new__(Session)
    j.spent = CAP - HOLD + 1
    with pytest.raises(Pause):
        await j.allow()


async def test_replay_all_completed(monkeypatch):
    async def forbidden(*args, **kwargs):
        pytest.fail("Потерян ранее завершённый вызов")

    monkeypatch.setattr(Session, "call", forbidden)
    j = object.__new__(Session)
    j.done = {
        a["key"]: a
        for a in map(json.loads, (DIR / "calls.jsonl").read_text().splitlines())
        if "status" in a
    }
    rows = loop.load(ROOT / "external.json")
    refs = loop.load(DIR / "meaning.json")
    for record in loop.load(DIR / "state.json")["history"]:
        if record["reasons"] == ["duplicate"]:
            continue
        name = record["name"]
        spec = loop.load(DIR / f"{name}.json")
        assert record["spec"] == spec
        runs = [await run(j, rows, refs, spec, n) for n in (0, 1)]
        assert await evaluate(j, rows, refs, runs) == loop.load(DIR / f"{name}-external.json")


def test_editor_does_not_read_examples():
    for line in (DIR / "requests.jsonl").read_text().splitlines():
        req = json.loads(line)
        if req["role"] == "editor":
            task = json.loads(req["user"])
            assert not ({"rows", "title", "url", "text", "refs"} & task.keys())
            if req["key"].startswith("editor/0/plan"):
                assert set(task) == {"choices", "previous"}
                continue
            if req["key"].startswith("editor/0/a"):
                assert set(task) <= {
                    "control",
                    "method",
                    "previous",
                    "last_instruction",
                    "experiment",
                    "avoid",
                    "instruction_goal",
                }
                for stage in ("control", "previous"):
                    assert set(task[stage]) == {"scores", "issues", "errors", "stability"}
                continue
            assert set(task["diagnostics"]) == {"extract", "isolated", "final"}
            for stage in task["diagnostics"].values():
                assert set(stage) == {"scores", "errors", "stability"}


def test_sensitivity_bounds_preserve_one_to_one():
    from eval.transfer.semantic_audit import interval

    rows = [{"id": "a", "topics": ["x", "y"]}]
    votes = {("x", "z"): {True, False}, ("y", "z"): {True, False}}
    result = interval(rows, {"a": ["z"]}, votes)
    assert result["correct"] == [0, 1]
    assert result["f1"] == [0, 0.6667]


async def test_remaining_never_resets():
    j = object.__new__(Session)
    j.count = j.checked = 200
    j.spent = 800_000
    j.cap = 1_000_000
    j.available = 2_000_000
    j.at_check = 760_000
    assert await j.room() == 200_000
    j.available = 60_000
    assert await j.room() == 20_000


async def test_retry_only_failed_service(tmp_path, monkeypatch):
    from eval.transfer import semantic_io
    from eval.transfer.semantic_score import Alignment

    j = object.__new__(Session)
    j.done = {}
    j.spent = 0
    monkeypatch.setattr(semantic_io, "DIR", tmp_path)

    async def room():
        return 2 * HOLD

    async def call(key, uid, *args):
        j.done[key] = {
            "key": key,
            "id": uid,
            "status": "ok" if "/retry/" in key else "InternalServerError",
            "tokens": [None, None],
        }

    monkeypatch.setattr(j, "room", room)
    monkeypatch.setattr(j, "call", call)
    args = (0, "test", Alignment, {"a": "text"})
    with pytest.raises(Pause):
        await j.batch("judge", *args)
    assert (await j.batch("judge", *args))["a"]["status"] == "ok"
    await j.batch("judge", *args)
    assert len(j.done) == 2
    with pytest.raises(Pause):
        await j.batch("extract", *args)
    assert (await j.batch("extract", *args))["a"]["status"] == "InternalServerError"
    assert len(j.done) == 3
    assert j.spent == 3 * HOLD
