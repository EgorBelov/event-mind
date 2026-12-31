import json
from math import nan

import pytest
from eval.outcome.collect import Goal, Outcome, grounded
from eval.outcome.diagnose import diagnose
from eval.outcome.report import accepted, fit_cutoffs, read, report


def test_grounding_requires_nonblank_exact_quote_and_deduplicates():
    card = {"title": "Семинар", "text": "Работа в команде"}
    sample = Outcome(
        goals=[
            Goal(request=r, quote=q)
            for r, q in [
                ("a", "Семинар"),
                ("a", "Работа"),
                ("b", "команде"),
                ("c", " "),
                ("d", "вне текста"),
                (" ", "Работа"),
            ]
        ]
    )
    assert grounded(card, sample) == ["a", "b"]


def test_eligibility_does_not_change_order_or_invent_scores():
    assert accepted([3, 5, 7, 2], [0.8, None, 0.9, 0.1], 0.8) == [3, 7]
    assert accepted([2, 4], [None, 0.7], 0.8) == []
    for ids, scores in [([1, 1], [1, 1]), ([2], []), ([2], [nan])]:
        with pytest.raises(ValueError):
            accepted(ids, scores, 0.5)


def test_extra_tasks_cannot_change_training():
    pools = [{"ids": [2, 1, 0]}]
    scores = [{"H9": [None, 0.9, 0.7], "subjects": [0.6, 0.9, 0.7]}]
    labels = [[0, 3, 1]]
    first = fit_cutoffs(pools, scores, labels)
    assert first["H9"]["pairs"] == 2
    assert first == fit_cutoffs([*pools, {"ids": [3]}], [*scores, {}], labels)


def test_new_labels_not_used_by_selector(monkeypatch, tmp_path):
    import importlib

    module = importlib.import_module("eval.outcome.report")
    stored = read("report")
    for key in ("older", "newer", "pools", "scores"):
        rows = read(key)
        if key in ("older", "newer"):
            labels = [(x["votes"], x["labels"]) for x in rows]
            for x, (v, y) in zip(rows, reversed(labels), strict=True):
                x["votes"], x["labels"] = v, y
        (tmp_path / f"{key}.json").write_text(json.dumps(rows))
    monkeypatch.setattr(module, "ROOT", tmp_path)
    changed = module.report()
    for ref, groups in changed.items():
        for name, block in groups.items():
            previous = stored[ref][name]
            for mode in ("subjects", "H9"):
                assert block["thresholds"][mode]["cut"] == pytest.approx(
                    previous["thresholds"][mode]["cut"]
                )
                assert [r[mode]["top"] for r in block["fresh"]["rows"]] == [
                    r[mode]["top"] for r in previous["fresh"]["rows"]
                ]


def test_replay_and_accounting():
    output = report()
    stored = read("report")
    for ref, groups in output.items():
        for name, block in groups.items():
            assert block["trained_on"] != name
            for method in ("subjects", "H9"):
                cut = block["thresholds"][method].pop("cut")
                assert cut == pytest.approx(stored[ref][name]["thresholds"][method].pop("cut"))
    assert output == stored
    diagnostics = diagnose()
    assert diagnostics == read("diagnosis")
    for groups in diagnostics.values():
        for modes in groups.values():
            for data in modes.values():
                slots = data["useful_slots"]
                assert slots == sorted(slots, reverse=True)
