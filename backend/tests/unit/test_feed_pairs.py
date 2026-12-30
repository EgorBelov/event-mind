import json
from math import nan

import pytest
from eval.feed.collect import ROOT
from eval.feed.pair_report import interval, order, report
from eval.feed.pairs import PairModel


def test_gate_and_stable_order():
    assert not order([-1, 0], gate=True)
    assert order([-1, 0, 1, 1], gate=True) == [2, 3]
    assert order([-1, 0, 1, 1], gate=False) == [2, 3, 1, 0]
    with pytest.raises(ValueError):
        order([nan], gate=False)
    assert interval([0, 0, 0]) == [0, 0]


def test_model_rejects_unverified_weights(tmp_path):
    (tmp_path / "model.onnx").write_bytes(b"unknown")
    with pytest.raises(ValueError, match="model.onnx"):
        PairModel(tmp_path)


def test_compare_stored_scores_without_encoder_or_network():
    data = report()
    expected = json.loads((ROOT / "pair_report.json").read_text())
    calibrated = data.pop("calibration")
    for ref, matrix in expected.pop("calibration").items():
        for actual, stored in zip(calibrated[ref], matrix, strict=True):
            assert actual == pytest.approx(stored, abs=1e-10, rel=1e-10)
    assert data == expected
    old = json.loads((ROOT / "report.json").read_text())["results"]
    for arm, baseline in old.items():
        assert data["median"][arm]["mean"] == baseline["full"]
    for arm in ("H3", "original"):
        for a, b in zip(
            data["median"][arm]["profiles"], data["median"][arm + "_order"]["profiles"], strict=True
        ):
            assert b["top"][: len(a["top"])] == a["top"]


def test_calibration_excludes_entire_goal_and_event():
    import numpy as np
    from eval.feed.calibration import predict

    rng = np.random.default_rng(77)
    x = rng.normal(size=(6, 10, 4))
    y = rng.integers(0, 2, size=(6, 10)).astype(float)
    expected = predict(x, y, 1, 3)
    y[1, :] = 1 - y[1, :]
    y[:, 3] = 1 - y[:, 3]
    y[1, 3] = 1 - y[1, 3]
    assert predict(x, y, 1, 3) == expected
    with pytest.raises(ValueError, match="Both classes"):
        predict(x, np.zeros_like(y), 1, 3)


def test_shortlist_ceiling_is_capped_and_deduplicated():
    from eval.feed.coverage import coverage

    data = coverage(json.loads((ROOT / "pair_report.json").read_text()))
    assert data == json.loads((ROOT / "coverage.json").read_text())
    for item in data.values():
        assert item["ceiling_hits"] <= item["slots"]
        for row in item["profiles"]:
            assert max(row["current"], row["h1"]) <= row["union"] <= row["current"] + row["h1"]
