"""Регрессии выбора способа и воспроизводимости реальных ответов без сети."""

import json
from copy import deepcopy

import pytest
from eval.transfer import semantic_graph
from eval.transfer.architecture_loop import progress, retire
from eval.transfer.architectures import combine, compute, grounded
from eval.transfer.live import ROOT, cases
from eval.transfer.semantic_io import DIR, Session, request_lines
from eval.transfer.semantic_loop import load
from eval.transfer.semantic_score import score


def test_retire_after_stagnation():
    h = {"method": "review", "loss": False, "accepted": False}
    assert not retire([h, h])
    assert retire([h, h, h])
    assert not retire([h, h, dict(h, accepted=True), h, h])
    assert not retire([h, h, dict(h, method="direct")])
    assert retire([dict(h, loss=True)] * 2)


def test_progress_is_paired_and_no_regression():
    initial = load(DIR / "s0023-wide.json")
    r = deepcopy(initial)
    for d in r["details"]:
        d["final"] = d["D2"]
        d["final"]["checks"]["false_events"] = []
    for m in r["metrics"]:
        m["final"]["public"]["f1"] += 0.03
    assert progress(r, initial)
    r["metrics"][0]["final"]["public"]["f1"] -= 0.001
    assert not progress(r, initial)
    r["metrics"][0]["final"]["public"]["f1"] += 0.001
    r["stability"]["final"]["synthetic"] -= 0.01
    assert not progress(r, initial)


def test_quotes_no_limit_and_failed_review():
    source = {"title": "1", "text": "2 3 4"}
    a = {
        "answer": {
            "topics": ["a", "b", "c", "d", "e"],
            "topic_evidence": ["2", "1", "нет", "3", "4"],
        },
        "seconds": 2,
        "tokens": [1, 2],
    }
    assert grounded(source, a)["answer"] == {
        "topics": ["a", "b", "d", "e"],
        "topic_evidence": ["2", "1", "3", "4"],
    }
    failed = combine(a, dict(a, answer=None))
    assert failed["answer"] is None and failed["tokens"] == [2, 4]


async def test_planner_changes_mechanism(tmp_path, monkeypatch):
    monkeypatch.setattr(semantic_graph, "DIR", tmp_path)

    class Mock:
        async def batch(self, *args):
            key, raw = next(iter(args[-1].items()))
            options = semantic_graph.graphs()
            choices = json.loads(raw)["choices"]
            assert choices
            for method in choices:
                assert semantic_graph.family(options[method]) != semantic_graph.family(
                    options["lesson/guide/"]
                )
            return {key: {"answer": {"mechanism": choices[0], "reason": "test"}}}

    state = {
        "index": 6,
        "history": [{"retired": True, "method": "lesson/guide/", "worst": 0.5, "reasons": []}],
    }
    await semantic_graph.choose(Mock(), state)
    assert await semantic_graph.choose(None, state)


async def test_replay_architectures(monkeypatch):
    async def forbidden(*args, **kwargs):
        pytest.fail("Повторная отправка")

    monkeypatch.setattr(Session, "call", forbidden)
    j = object.__new__(Session)
    j.done = {
        a["key"]: a
        for a in map(json.loads, (DIR / "calls.jsonl").read_text().splitlines())
        if "status" in a
    }
    rows = load(ROOT / "external.json") + cases("transfer")
    import os

    for h in load(DIR / "research.json")["history"]:
        name = h["name"]
        if ("retriev" in h["method"] or h["method"] == "neighbors") and not os.getenv(
            "Q2I_ENCODER"
        ):
            continue
        report = load(DIR / f"{name}-wide.json")
        runs = [
            await compute(j, rows, load(DIR / f"{name}.json"), i)
            for i in range(len(report["metrics"]))
        ]
        assert_replay(await score(j, rows, {}, runs), report)


def assert_replay(actual, expected):
    # Между платформами последние разряды весов могут отличаться.
    # Решения, метрики, ключи и порядок по-прежнему сравниваем точно.
    expected = deepcopy(expected)
    for run in expected["details"]:
        for key, weights in run.get("weights", {}).items():
            run["weights"][key] = pytest.approx(weights, abs=1e-12, rel=0)
    assert actual == expected


def test_replay_tolerance_only_for_weights():
    report = {"details": [{"weights": {"a": [0.3]}}], "metrics": [0.3]}
    other = deepcopy(report)
    other["details"][0]["weights"]["a"] = [0.1 + 0.2]
    assert_replay(other, report)
    other["metrics"] = [0.1 + 0.2]
    with pytest.raises(AssertionError):
        assert_replay(other, report)
    other["metrics"] = [0.3]
    other["details"][0]["weights"]["a"] = [0.300001]
    with pytest.raises(AssertionError):
        assert_replay(other, report)


def test_eligibility_quote_and_rejection():
    from eval.transfer.eligibility import eligible

    row = {"title": "Материал занятия", "text": "Описание"}
    assert eligible(row, {"technical_program": True, "supporting_quote": "занятия"})
    assert not eligible(row, {"technical_program": True, "supporting_quote": "выдумано"})
    assert not eligible(row, {"technical_program": False, "supporting_quote": "Описание"})


def test_no_exposure_or_screen_promotion():
    state = load(DIR / "research.json")
    history = []
    for h in state["history"]:
        if history and history[-1].get("retired"):
            assert h["method"] != history[-1]["method"]
        history.append(h)
        if retire(history):
            assert h.get("retired")
        if not h["full"]:
            assert not h["accepted"]
            assert h["split"] == "wide"
    for split in state["used"]:
        assert any(
            h["split"] == split and (DIR / (h["name"] + "-frozen.json")).exists() for h in history
        )


def test_audit_has_no_model_identifiers_or_scores():
    seen = 0
    for line in request_lines(DIR):
        r = json.loads(line)
        if r["role"] == "audit":
            assert set(json.loads(r["user"])) == {"source", "meaning", "options"}
            seen += 1
    assert seen >= 44


def test_reference_and_teaching_folds():
    from eval.transfer.teaching import folds, training

    left, right = folds()
    assert len(left) == 44 and len(right) == 48
    for target, expected in [(left, right), (right, left)]:
        for row in target:
            assert training(row) == expected
    labels = load(DIR / "reference-ru.json")["items"]
    audit = load(DIR / "uncertainty.json")
    assert set(labels) == set(audit["rejected"] + audit["unstable_reference"])


def test_weight_features_independent_of_names():
    from eval.transfer.stacking import features

    for mode in ("agreement", "rank", "size"):
        assert features([["x", "y"], ["y"]], "y", mode) == features([["a", "b"], ["b"]], "b", mode)
