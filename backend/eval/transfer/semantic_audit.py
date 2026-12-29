"""Диагностика неоднозначных оценок без изменения метрик и доступа редактора."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from eval.transfer.live import Row
from eval.transfer.semantic_io import DIR
from eval.transfer.semantic_score import matches


def outcomes(home: Path) -> dict[tuple[str, str], set[bool]]:
    answers = {
        a["key"]: a["answer"]
        for a in map(json.loads, (home / "calls.jsonl").read_text().splitlines())
        if a.get("answer") and a["key"].startswith("judge/")
    }
    votes: dict[tuple[str, str], set[bool]] = defaultdict(set)
    for r in map(json.loads, (home / "requests.jsonl").read_text().splitlines()):
        if r["key"] not in answers:
            continue
        p = json.loads(r["user"])
        if p["kind"] != "codes":
            continue
        links = {(a["left"], a["right"]) for a in answers[r["key"]]["pairs"]}
        for i, x in enumerate(p["left"]):
            for j, y in enumerate(p["right"]):
                votes[x, y].add((i, j) in links)
    return votes


def interval(rows: list[Row], pred: Row, votes: dict[tuple[str, str], set[bool]]) -> Row:
    tp = [0, 0]
    gold = returned = 0
    for row in rows:
        a, b = row["topics"], pred[row["id"]]
        gold += len(a)
        returned += len(b)
        for k in (0, 1):
            edges = []
            for i, x in enumerate(a):
                for j, y in enumerate(b):
                    v = votes.get((x, y), set())
                    if x == y or (True in v and (k or False not in v)):
                        edges.append({"left": i, "right": j})
            tp[k] += matches(a, b, {"pairs": edges})
    return {
        "correct": tp,
        "expected": gold,
        "predicted": returned,
        "f1": [round(2 * n / (gold + returned), 4) if gold + returned else None for n in tp],
    }


def audit(home: Path = DIR) -> Row:
    votes = outcomes(home)
    rows = [r for r in json.loads((home.parent / "external.json").read_text()) if r["url"]]
    versions: dict[str, Any] = {}
    for path in sorted(home.glob("s*-external.json")):
        r = json.loads(path.read_text())
        versions[path.stem.split("-")[0]] = {
            stage: [interval(rows, d["pred"][stage], votes) for d in r["details"]]
            for stage in ("D2", "isolated", "final")
        }
    return {
        "observed_pairs": len(votes),
        "conflicts": [list(p) for p in sorted(votes) if len(votes[p]) > 1],
        "public": versions,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
