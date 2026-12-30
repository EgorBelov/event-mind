import json

from eval.audit.data import ROOT
from eval.audit.facets import decode, payloads
from eval.audit.human import score


def test_reviewer_scores_keep_prior_file_and_predictions():
    report = json.loads((ROOT / "human_scores.json").read_text())
    old = json.loads((ROOT / "comparison.json").read_text())
    predictions = json.loads((ROOT / "predictions.json").read_text())
    for name in report["reviewer"]:
        assert report["assistant"][name]["runs"] == old["pilot"]["all"][name]["runs"]
        actual = score(report["labels"], predictions[name])
        for a, b in zip(actual["runs"], report["reviewer"][name]["runs"], strict=True):
            assert a["strict"] == b["strict"] and a["it"] == b["it"]


def test_only_content_sent_and_exact_citations_accepted():
    rows = [
        {"id": "item", "title": "Занятие", "text": "Предмет", "topics": ["secret"], "url": "hidden"}
    ]
    base = {("0", "item"): {"summary": "Описание", "topics": ["secret"]}}
    assert payloads("facets", rows, "0", base) == {"item": "Занятие\nПредмет"}
    assert payloads("summary", rows, "0", base) == {"item": "Описание"}
    assert decode(
        {
            "subject": [{"code": "new", "quote": "текст"}],
            "practice": [{"code": "extra", "quote": "пусто"}],
        },
        "текст",
    ) == ["new"]
