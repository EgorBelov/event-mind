"""Оценка полей отдельно от подбора. Отказ не удаляет пример из знаменателя."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from statistics import median
from typing import Any

from eval.topics.canonical import canonical
from eval.topics.evidence import refine
from eval.topics.focus import focus
from eval.topics.live import CONTROL, PAIRED, TRIAL, dataset, digest, schedule
from eval.topics.specific import refine_topics
from eval.topics.subject import recover, subject

Row = dict[str, Any]
WORDS = {
    "databases": r"\b(?:postgresql|postgres|mysql|sqlite|sql|субд|бд|баз[аы] данных)\b",
    "python": r"\bpython\b",
    "go": r"\bgo\b",
    "javascript": r"\bjavascript\b",
    "rust": r"\brust\b",
    "backend": r"\bсерверн\w*",
    "frontend": r"\b(?:реакт|react|vue|интерфейс\w*)\b",
    "devops": r"\b(?:kubernetes|devops)\b",
    "qa": r"\bтестирован\w+",
    "ai_ml": r"машинн\w+ обучен\w+|\bpytorch\b",
    "cybersecurity": r"кибербезопасн\w+",
}
TECHNOLOGIES = (
    "Python Go Java JavaScript Rust PostgreSQL MySQL SQLite SQL React TypeScript Vue "
    "FastAPI Django OpenMP Temporal PyTorch TensorFlow Kubernetes Docker Playwright "
    "Redis Kafka GitLab Jenkins ClickHouse MongoDB Oracle Linux C# .NET"
).split()


def mentions(text: str) -> set[str]:
    return {
        t.casefold() for t in TECHNOLOGIES if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", text, re.I)
    }


def prf(pairs: list[tuple[set[str], set[str]]]) -> Row:
    tp = sum(len(a & b) for a, b in pairs)
    fp = sum(len(b - a) for a, b in pairs)
    fn = sum(len(a - b) for a, b in pairs)

    def div(n: int, d: int) -> float | None:
        return round(n / d, 4) if d else None

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),
        "f1": div(2 * tp, 2 * tp + fp + fn),
    }


def topics(rows: list[Row], predicted: dict[str, list[str]]) -> Row:
    pairs = [(set(row["topics"]), set(predicted[row["id"]])) for row in rows]
    return {
        **prf(pairs),
        "n": len(rows),
        "exact": sum(a == b for a, b in pairs),
        "errors": {
            row["id"]: {"missing": sorted(a - b), "extra": sorted(b - a)}
            for row, (a, b) in zip(rows, pairs, strict=True)
            if a != b
        },
    }


def guardrails(rows: list[Row], answers: dict[str, Row], attempts: list[Row]) -> Row:
    event = []
    tech = []
    fmt = []
    day = []
    ungrounded = {}
    missing = []
    false_events = []
    for row in rows:
        key = row["id"]
        a = answers[key]
        event.append(({"it"} if row["topics"] else set(), {"it"} if a.get("is_event") else set()))
        if not row["topics"]:
            if a.get("is_event"):
                false_events.append(key)
            continue
        if not a.get("is_event"):
            a = {}
        tech.append(
            ({t.casefold() for t in row["tech"]}, {t.casefold() for t in a.get("tech_stack", [])})
        )
        if row["format"]:
            fmt.append(({row["format"]}, {a["format"]} if a.get("format") else set()))
        day.append(
            ({row["date"]} if row["date"] else set(), {a["date"]} if a.get("date") else set())
        )
        source = row["title"] + "\n" + row["text"]
        extra = mentions(a.get("summary", "")) - mentions(source)
        if extra:
            ungrounded[key] = sorted(extra)
        if not a.get("summary"):
            missing.append(key)
    times = sorted(r["seconds"] for r in attempts)
    totals = [sum(r["tokens"][i] or 0 for r in attempts) for i in [0, 1]]
    return {
        "it": prf(event),
        "false_events": false_events,
        "tech": prf(tech),
        "format": prf(fmt),
        "day": prf(day),
        "extra_tech_in_summary": ungrounded,
        "missing_summary": missing,
        "attempts": len(times),
        "failures": sum(r["status"] != "ok" for r in attempts),
        "unknown_usage": sum(None in r["tokens"] for r in attempts),
        "tokens": totals,
        "median": round(median(times), 4),
        "p95": times[math.ceil(0.95 * len(times)) - 1],
    }


def report(path: Path) -> Row:
    data = json.loads(path.read_text())
    meta = data["meta"]
    if meta["data"] != digest(dataset(meta["split"]).read_text()) or meta["prompts"] != {
        "base": digest(CONTROL),
        "prompt": digest(TRIAL),
    }:
        raise ValueError("Изменены входы или инструкции")
    split = meta["split"]
    rows = json.loads(dataset(meta["split"]).read_text())[split]
    result: Row = {}
    last: dict[str, Row] = {}
    versions = {"base": "normalizer-v5", "prompt": "q2-topics"}
    for attempt in data["attempts"]:
        uid = attempt["id"]
        answer = attempt["answer"]
        if (attempt["status"] == "ok") != bool(answer):
            raise ValueError("Статус попытки не совпадает с наличием ответа")
        if answer and (
            answer["llm_provider"] != "gigachat:" + meta["model"]
            or answer["prompt_version"] != versions[uid.split("/")[1]]
        ):
            raise ValueError("Ответ другой модели или версии инструкции")
        if uid in last and last[uid]["status"] == "ok":
            raise ValueError("Повтор успешного ответа")
        last[uid] = attempt
    if set(last) != {f"{k}/{arm}/{r}" for k, arm, r in schedule(split)}:
        raise ValueError("Набор попыток не совпадает с планом")
    for repeat in (0, 1):
        subset = [r for r in rows if f"{r['id']}/base/{repeat}" in last]
        table: Row = {}
        result["repeat" if repeat else "main"] = table
        literal = {
            r["id"]: [
                t for t, exp in WORDS.items() if re.search(exp, r["title"] + " " + r["text"], re.I)
            ]
            for r in subset
        }
        table["literal"] = topics(subset, literal)
        for arm in ("base",) if split not in PAIRED else ("base", "prompt"):
            suffix = f"/{arm}/{repeat}"
            answers = {r["id"]: last[r["id"] + suffix]["answer"] or {} for r in subset}
            attempts = [r for r in data["attempts"] if r["id"].endswith(suffix)]
            table[arm + "_checks"] = guardrails(subset, answers, attempts)
            predicted = {k: v.get("topics", []) for k, v in answers.items()}
            corrected = {r["id"]: refine(predicted[r["id"]], r["title"], r["text"]) for r in subset}
            alternatives = [(arm, predicted), (arm + "_local", corrected)]
            if arm == "base":
                alternatives.append(
                    (
                        "specific",
                        {
                            r["id"]: refine_topics(predicted[r["id"]], r["title"], r["text"])
                            for r in subset
                        },
                    )
                )
                focused = {
                    r["id"]: subject(predicted[r["id"]], r["title"], r["text"]) for r in subset
                }
                alternatives.append(("subject", focused))
                recovered = dict(focused)
                for row in subset:
                    key = row["id"]
                    answer = answers[key]
                    if answer and not recovered[key]:
                        recovered[key] = recover(
                            row["title"], row["text"], answer["tech_stack"], answer["event_type"]
                        )
                alternatives.append(("recovered", recovered))
                alternatives.append(("canonical", {k: canonical(v) for k, v in recovered.items()}))
                alternatives.append(
                    (
                        "focus",
                        {
                            r["id"]: focus(canonical(recovered[r["id"]]), r["title"], r["text"])
                            for r in subset
                        },
                    )
                )
                table["recovered_checks"] = guardrails(
                    subset,
                    {
                        k: {**v, "is_event": True, "summary": ""}
                        if recovered[k] and not v.get("is_event")
                        else v
                        for k, v in answers.items()
                    },
                    attempts,
                )
            for name, mapping in alternatives:
                table[name] = topics(subset, mapping)
                for public in (True, False):
                    group = [r for r in subset if bool(r["url"]) == public]
                    table[name + ("_public" if public else "_synthetic")] = topics(group, mapping)
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            {Path(p).stem: report(Path(p)) for p in sys.argv[1:]}, indent=2, ensure_ascii=False
        )
    )
