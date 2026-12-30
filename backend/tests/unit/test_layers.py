import json

import pytest
from eval.layers import run
from eval.layers.blind import PARENT, labels, supported
from eval.layers.score import category, compare, primary, project


def test_separated_and_supported():
    item = {
        "it": True,
        "subjects": [{"question": "Проектирование", "branches": ["build.design"], "quote": "x"}],
        "technologies": [{"name": "Foo", "role": "инструмент"}],
    }
    result = project("typed", "1", item, {"title": "Foo", "text": "y"}, {}, {})
    assert result["root"] == ["build"] and result["leaf"] == ["design"]
    assert result["unsupported"] == 1 and result["unquoted_tools"] == 0
    assert not supported({"title": "A", "text": "B"}, {"quote": "A B"})
    assert category("new.field") == ("new", "new.field")
    assert category("build.unknown") == ("build", "build.unknown")
    assert labels("D2", {"topics": ["x"]})[0]["quote"] == ""


def test_arms_and_blinding():
    assert len(run.jobs()) == len(set(run.jobs())) == 9
    assert len(PARENT) == sum(len(children) for _, children in run.CATALOG.values())
    item = {
        "title": "Alpha",
        "text": "Beta",
        "id": "private",
        "subjects": ["private"],
        "topics": ["private"],
    }
    # Input validation rejects any extra keys before prompt construction.
    for arm in ("review", "D2", "typed"):
        _, user, _ = run.prompt(arm, {k: item[k] for k in ("title", "text")})
        assert "private" not in user and "Alpha" in user and "Beta" in user
    assert len(primary()) == 24


def test_log_rejects_unconfirmed_request(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "HOME", tmp_path)
    (tmp_path / "ledger.jsonl").write_text(json.dumps({"key": "pending"}))
    with pytest.raises(ValueError, match="Pending"):
        run.logs()


def test_metric_does_not_exclude_empty_or_unknown():
    ref = {"a": {"root": ["x"]}, "b": {"root": []}}
    wrong = {"a": {"root": []}, "b": {"root": ["unknown"]}}
    result = compare(["a", "b"], ref, [ref, wrong], ["root"])["root"]
    assert result["stable"] == 0
    assert result["runs"][1]["fp"] == result["runs"][1]["fn"] == 1


def test_published_comparison_replays_without_source_text_or_keys():
    from eval.layers.sample import ROOT
    from eval.layers.table import table

    assert table() == (ROOT / "results.md").read_text()
    cost = json.loads((ROOT / "cost.json").read_text())
    assert len(cost) == 216 and sum(r["micro"] for r in cost.values()) <= run.LIMIT
    assert all(r["status"] == "ok" for r in cost.values())
