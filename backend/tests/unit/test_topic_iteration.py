"""Проверки сохранённых измерений, без сетевых вызовов."""

import json

import pytest
from eval.transfer.iterate import (
    DISCIPLINE,
    HOME,
    ROOT,
    SPLITS,
    cases,
    feedback,
    measure,
    rank,
    sample,
    unique,
)


def test_no_repeat_and_no_examples_in_feedback() -> None:
    seen: set[str] = set()
    unique(DISCIPLINE, seen)
    with pytest.raises(ValueError):
        unique("  " + DISCIPLINE.upper().replace(" ", "   "), seen)
    data = json.loads((HOME / "D2.json").read_text())
    message = feedback(data)
    for key in data["all"]["errors"]:
        assert key not in message
    assert "errors" not in message


def test_separate_reserve() -> None:
    rows = [r for s in (*SPLITS, "dev") for r in cases(s)]
    reserve = json.loads((ROOT / "reserve.json").read_text())
    assert len(reserve) == 16
    # Короткие общие заголовки могут совпадать у разных программ.
    for field in ("id", "text", "url"):
        assert not {r[field] for r in reserve if r[field]} & {r[field] for r in rows}


@pytest.mark.parametrize("stage", [1, 2])
def test_replay_iterations(stage: int) -> None:
    rows = [r for s in SPLITS for r in cases(s)]
    if stage == 1:
        rows = sample(rows)
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == (36 if stage == 1 else 56)
    assert sum(bool(r["url"]) for r in rows) * 2 == len(rows)
    runs = [
        a
        for s in SPLITS
        for a in json.loads((ROOT / "d2" / f"{s}.json").read_text())["attempts"]
        if a["id"].endswith("/trial/0") and a["id"].split("/")[0] in ids
    ]
    control = json.loads((HOME / f"control{stage}.json").read_text())
    assert measure(rows, runs) == control
    seen: set[str] = set()
    unique(DISCIPLINE, seen)
    for name in ("first", "second"):
        data = json.loads((HOME / f"{stage}-{name}.json").read_text())
        unique(data["prompt"], seen)
        assert data["inputs"] == ids
        assert set(data["runs"]) == set(ids)
        result = measure(rows, list(data["runs"].values()))
        assert result == data["metrics"]
        assert rank(result)[0] <= result["public"]["precision"]
