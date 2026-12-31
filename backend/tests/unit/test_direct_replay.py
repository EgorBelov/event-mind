import json

import pytest
from eval.fusion.direct import ROOT, Batch, report, shuffle
from pydantic import ValidationError


def test_replay_direct_without_live_inputs() -> None:
    assert report() == json.loads((ROOT / "direct_report.json").read_text())


def test_direct_batch_requires_one_valid_grade_per_unique_candidate() -> None:
    with pytest.raises(ValueError):
        shuffle([0] * 20, "test")
    for invalid in [[0] * 19, [0] * 21, [0] * 19 + [4], [True] * 20]:
        with pytest.raises(ValidationError):
            Batch(grades=invalid)
