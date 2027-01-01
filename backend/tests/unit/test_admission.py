import json
from pathlib import Path

import pytest
from eval.feed.admission import Assessment, measure, ordered, packet

from eventmind.application.recommender.utility import Verdict


def test_focus_keeps_missing_goal_profile_and_only_changes_explicit_context() -> None:
    for goals in ([], ["Учусь работать с данными"]):
        profile = {
            "goals": goals,
            "role": "Аналитик",
            "level": "junior",
            "stack": [],
            "interests": ["data"],
        }
        raw = json.dumps({"mode": "feed", "profile": profile, "events": {"1": "Анонс"}})
        body = json.dumps([["system", raw], Verdict.model_json_schema()])
        context = json.loads(packet(body, "focus")[1].content)
        assert context["events"] == {"1": "Анонс"}
        assert ("interests" in context["profile"]) == (not goals)
        assert packet(body, "link")[1].content == raw


def test_connection_and_complete_assessment_required() -> None:
    partial = {"use": "разбор метода", "fit": "partial"}
    direct = {"use": "решение задачи", "fit": "direct"}
    absent = {"use": "", "fit": "none"}
    for rows in (
        [partial],
        [direct, absent, partial, direct],
        [dict(partial, use=" "), direct, absent],
    ):
        with pytest.raises(ValueError):
            ordered(
                [8, 2, 7],
                Assessment.model_validate(
                    {"matches": {str(i): row for i, row in enumerate(rows, 1)}}
                ),
            )
    valid = Assessment.model_validate({"matches": {"1": partial, "2": direct, "3": absent}})
    assert ordered([8, 2, 7], valid) == [2, 8]


def test_distinguish_losses_and_reject_out_of_pool() -> None:
    saved = {"pool": list(range(7)), "lost_before": [7]}
    result = measure(list(range(6)), saved, [2] * 8)
    assert (result["before"], result["rejected"], result["below"]) == (1, [6], [5])
    with pytest.raises(AssertionError):
        measure([7], saved, [2] * 8)


def test_interrupted_assessment_is_reserved_and_never_accepted(tmp_path: Path) -> None:
    from eval.feed.admission import record_failure
    from eval.feed.utility_data import Series

    path = tmp_path / "calls.jsonl"
    path.write_text(json.dumps({"id": "request", "sig": "test"}) + "\n")
    record_failure(path, "request", "Interrupted", None)
    meter = Series(tmp_path, False, 1)
    assert meter.remaining == 0 and meter.used == 80000
    failure = meter.history["request"]
    assert failure["tokens"] is None
    with pytest.raises(ValueError):
        ordered([1], Assessment.model_validate(failure["answer"]))
