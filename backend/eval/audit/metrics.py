"""Офлайн-проверка по фиксированным полям. Без вызова модели."""

import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

from eval.audit.collect import CASES
from eventmind.application.ingestion.normalizer import supported_date

TECH = (
    "Python PostgreSQL Kubernetes Docker SQL Wireshark React TypeScript "
    "PyTorch Go Java FastAPI Vue TensorFlow"
).split()


def mentions(text: str) -> set[str]:
    return {t.casefold() for t in TECH if re.search(rf"\b{t}\b", text, flags=re.I)}


def score(path: Path, *, check_year: bool = False) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if data["meta"]["sha256"] != hashlib.sha256(CASES.read_bytes()).hexdigest():
        raise ValueError("Набор изменился")
    cases = json.loads(CASES.read_text())[data["meta"]["split"]]
    answers = data["answers"]
    if data["meta"].get("variant"):
        cases = {"profiles": cases["profiles"]}
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    errors = []

    def add(key: str, field: str, expected: str, values: list[str] | set[str]) -> None:
        gold = set(expected.casefold().split())
        actual = {t.casefold() for t in values if t}
        row = counts[field]
        row[0] += len(gold & actual)
        row[1] += len(actual - gold)
        row[2] += len(gold - actual)
        if gold != actual:
            errors.append([key, field, sorted(actual - gold), sorted(gold - actual)])

    for key, title, raw, _, gold in cases.get("events", []):
        a = answers[key]
        add(key, "it", "yes" if gold else "", ["yes"] if a.get("is_event") else [])
        add(key, "all_it", "yes" if gold else "", ["yes"])
        if not gold:
            continue
        topics, stack, fmt, level, day, *bounds = gold
        add(key, "literal_event", stack, mentions(title + " " + raw))
        if not a.get("is_event"):
            a = {}
        if check_year and not supported_date(a.get("date", ""), title + "\n" + raw):
            a = dict(a, date="", start_at=None, end_at=None)
        add(key, "topics", topics, a.get("topics", []))
        add(key, "tech_stack", stack, a.get("tech_stack", []))
        for name, value in (("format", fmt), ("level", level), ("date", day)):
            add(key, name, value, [a.get(name, "")])
        for i, name in enumerate(("start_at", "end_at")):
            actual = a.get(name)
            times = []
            if actual and not a.get("date_only"):
                times.append(datetime.fromisoformat(actual).isoformat(timespec="minutes"))
            add(key, name, f"{day}T{bounds[i]}+03:00" if bounds else "", times)
        if a.get("date_text") and a["date_text"] not in title + "\n" + raw:
            raise ValueError("Неверная цитата")
    for key, text, level, stack, interests, anti, goals in cases["profiles"]:
        a = answers[key]
        add(key, "literal_profile", stack, mentions(text))
        add(key, "experience", level, [a.get("level", "")])
        add(key, "stack", stack, a.get("stack", []))
        add(key, "interests", interests, a.get("interests", []))
        add(key, "anti", anti, a.get("anti_interests", []))
        add(key, "goal_tech", goals, mentions(" ".join(a.get("goals", []))))

    def ratio(n: int, d: int) -> float | None:
        return round(n / d, 4) if d else None

    metrics = {
        name: [tp, fp, fn, ratio(tp, tp + fp), ratio(tp, tp + fn), ratio(2 * tp, 2 * tp + fp + fn)]
        for name, (tp, fp, fn) in counts.items()
    }
    cost = {}
    for group, rows in cases.items():
        ids = {row[0] for row in rows}
        attempts = [a for a in data["attempts"] if a[0] in ids]
        durations = sorted(a[2] for a in attempts)
        cost[group] = {
            "attempts": len(durations),
            "failed": sum(a[1] != "ok" for a in attempts),
            "median": median(durations),
            "p95": durations[math.ceil(0.95 * len(durations)) - 1],
            "tokens": [sum(a[i] or 0 for a in attempts) for i in [3, 4]],
            "missing_usage": sum(a[3] is None for a in attempts),
        }
    return {"metrics": metrics, "errors": errors, "cost": cost}


if __name__ == "__main__":
    report = {}
    for arg in sys.argv[1:]:
        path = Path(arg)
        report[path.stem] = score(path)
        if path.stem in ("dev", "test"):
            report[path.stem + "_year"] = score(path, check_year=True)
    print(json.dumps(report, indent=2))
