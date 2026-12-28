"""Доля решений GigaChat, изменённых Q2 на данных разработки. Без повторов."""

import json

from eval.topics.live import ROOT as Q2
from eval.topics.live import SPLITS, dataset
from eval.topics.metrics import topics
from eval.transfer.live import Row
from eval.transfer.score import predict


def audit() -> Row:
    rows = []
    answers = {}
    for split in SPLITS:
        rows.extend(json.loads(dataset(split).read_text())[split])
        for a in json.loads((Q2 / f"{split}.json").read_text())["attempts"]:
            if a["id"].endswith("/base/0"):
                answers[a["id"].split("/")[0]] = a["answer"]
    if len(answers) != len(rows):
        raise ValueError("Наборы пересекаются или неполны")
    scores = {}
    for variant in ("base", "canonical", "legacy"):
        predictions = {
            r["id"]: predict(r, answers[r["id"]], variant, saved=True).get("topics", [])
            for r in rows
        }
        scores[variant] = topics(rows, predictions)
    before, after = scores["canonical"]["errors"], scores["legacy"]["errors"]
    changed = [r["id"] for r in rows if before.get(r["id"]) != after.get(r["id"])]
    return {
        "scores": scores,
        "changed": changed,
        "revived": [k for k in changed if not (answers[k] or {}).get("is_event")],
        "corrected": [k for k in changed if k not in after],
        "lost": [k for k in changed if k not in before],
    }


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
