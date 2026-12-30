import json

from eval.audit.compare import evaluate, evidence, history, prf
from eval.audit.data import ROOT, grams
from eval.transfer.semantic_io import request_lines, request_path


def test_partial_credit_is_one_to_one():
    tree = {("parent", "x"), ("parent", "y")}
    stats = evaluate([(["x", "y"], ["parent"])], tree)
    assert stats["strict"]["tp"] == 0
    assert stats["hierarchical"] == prf(0.5, 2, 1)
    assert evaluate([(["x"], ["y"])], tree)["hierarchical"]["tp"] == 0
    assert evaluate([(["x", "parent"], ["parent"])], tree)["hierarchical"]["tp"] == 1
    assert evaluate([(["new"], ["new"])], tree)["strict"]["f1"] == 1
    assert prf(0, 0, 0)["f1"] is None


def test_evidence_requires_grounding():
    assert evidence(["a", "b"], ["a b", "b fake"], "a b") == (1, 2, 2)
    assert evidence(["a", "b"], ["a b", "a"], "a b") == (2, 2, 2)
    assert grams("AA,   Bb c d e") == grams("aa bb c d E")


def test_audit_partition_and_legacy():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    groups = {
        split: {
            k
            for name, v in manifest.items()
            if name != "gold.zip" and v["split"] == split
            for k, _ in v["records"]
        }
        for split in ["development", "test"]
    }
    assert not groups["development"] & groups["test"]
    assert len(groups["development"] | groups["test"]) >= 100
    refs = json.loads((ROOT / "provisional.json").read_text())["rows"]
    assert set(refs) <= groups["development"]
    for runs in json.loads((ROOT / "predictions.json").read_text()).values():
        assert len(runs) == 2
        for r in runs:
            assert set(r["gate"]) == set(refs)
    report = json.loads((ROOT / "comparison.json").read_text())
    assert history() == report["legacy_public"]


def test_journal_isolation(tmp_path):
    path = request_path(tmp_path)
    path.write_text("a\n")
    assert list(request_lines(tmp_path)) == ["a\n"]
    with path.open("a") as f:
        f.truncate(45000000)
    assert request_path(tmp_path).name == "requests-0001.jsonl"


def test_blind_copy():
    import pytest
    from eval.audit.annotate import validate

    template = {"a": ["Заголовок", "Текст"]}
    answer = {"a": ["Заголовок", "Текст", "да", "Предмет", "Текст", "Рубрика", ""]}
    validate(template, answer)
    answer["a"][4] = "Вымысел"
    with pytest.raises(ValueError):
        validate(template, answer)
