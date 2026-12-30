import json

import pytest
from eval.length.report import boundary, ordered, report, select
from eval.length.run import ROOT, document


def test_order_and_empty_query():
    assert ordered([9, 8, 7], [1, 1, 0]) == [9, 8, 7]
    assert ordered([0, 2], [0, -1], 0) == []
    assert ordered([0, 2], [0, -1], 0, inclusive=True) == [0]
    with pytest.raises(ValueError):
        ordered([1, 1], [1, 2])
    with pytest.raises(ValueError):
        ordered([1], [float("nan")])
    with pytest.raises(ValueError):
        ordered([1], [1, 2])


def test_candidate_text():
    row = {"title": "Встреча", "text": "Описание"}
    assert document(row, []) == "Встреча\nОписание"
    assert document(row, [{"subject": "Задача"}]) == "Встреча\nЗадача"


def test_cutoff_training_and_selection():
    cut = boundary([[-2, -1, 1, 2]], [[0, 1, 2, 3]])
    assert cut == pytest.approx(0, abs=1e-10)
    with pytest.raises(ValueError):
        boundary([[1, 2]], [[3, 3]])
    with pytest.raises(ValueError):
        boundary([[1, 2]], [[3, 0]])
    results = select([[2, 3, 4]], [[1, 2, -1]], 1.5)
    assert results == {"order": [[3, 2, 4]], "H6": [[3, 2]], "H7": [[3]]}


def test_transfer_and_replay():
    output = report()
    saved = json.loads((ROOT / "report.json").read_text())
    for label in ("median", "first", "second"):
        for name, other in [("older", "newer"), ("newer", "older")]:
            group = output[label][name]
            assert group["trained_on"] == other
            assert group.pop("cutoff") == pytest.approx(saved[label][name].pop("cutoff"))
            arms = group["arms"]
            for key in ("H6", "H7"):
                arm = arms[key]
                assert sum(arm["losses"].values()) + arm["full"]["hits"] == 5 * len(group["full"])
                for short, long in zip(arm["profiles"], arms["order"]["profiles"], strict=True):
                    assert short["top"] == long["top"][: len(short["top"])]
    assert output == saved


def test_gate_stops_on_first_match_and_replays_negatives():
    from eval.length.gate import experiment, gate

    assert gate([], 0) == (False, 0)
    assert gate([-2, 0, 1], 0) == (True, 2)
    assert gate([-3, -1], 0) == (False, 2)
    assert experiment() == json.loads((ROOT / "gate.json").read_text())


def test_held_catalog_labels_do_not_change_its_decisions(monkeypatch, tmp_path):
    import importlib

    module = importlib.import_module("eval.length.report")
    before = report()["median"]["older"]
    # Perturb an isolated copy of the scored catalog only. Keep grade groups intact.
    refs = json.loads((module.OLD / "machine.json").read_text())
    for item, label in zip(refs, [r["labels"] for r in refs][::-1], strict=True):
        item["labels"] = label
    (tmp_path / "machine.json").write_text(json.dumps(refs))
    monkeypatch.setattr(module, "OLD", tmp_path)
    after = report()["median"]["older"]
    assert before["cutoff"] == after["cutoff"]
    for arm in ("order", "H6", "H7"):
        assert [x["top"] for x in before["arms"][arm]["profiles"]] == [
            x["top"] for x in after["arms"][arm]["profiles"]
        ]
