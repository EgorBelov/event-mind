"""Офлайн-проверка Q2R, включая неудачные попытки и расхождения по идентификаторам."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from eval.topics.accept import METRICS
from eval.topics.legacy import apply_subject
from eval.topics.live import ROOT as Q2
from eval.topics.metrics import guardrails, topics
from eval.transfer.live import DEEPSEEK, GIGA, ROOT, SCHEMAS, Row, cases, metadata, schedule
from eventmind.application.ingestion import normalizer as norm

VARIANTS = ("base", "legacy", "canonical", "prompt", "evidence")


def supported(row: Row, raw: Row) -> tuple[list[str], list[int]]:
    accepted, dropped = [], []
    quotes = raw.get("topic_evidence", [])
    for i, topic in enumerate(raw.get("topics", [])):
        quote = quotes[i].strip() if i < len(quotes) else ""
        if quote and (quote in row["title"] or quote in row["text"]):
            accepted.append(topic)
        else:
            dropped.append(i)
    return accepted, dropped


def predict(row: Row, raw: Row | None, variant: str, *, saved: bool = False) -> Row:
    if raw is None:
        return {}
    if saved:
        value = norm.NormalizedResult(**raw)
    else:
        arm = "trial" if variant in ("prompt", "evidence") else "base"
        event = SCHEMAS[arm].model_validate(raw)
        if variant == "evidence":
            event.topics = supported(row, raw)[0]
        value = norm.postprocess(event, source=row["title"] + "\n" + row["text"])
    if variant == "legacy":
        apply_subject(value, row["title"], row["text"])
    elif variant != "base":
        value.topics = norm.canonical(value.topics)
    return asdict(value)


def checked(split: str, data: Row) -> list[Row]:
    meta = data["meta"]
    model = meta.get("model")
    if model not in (GIGA, DEEPSEEK) or meta != dict(
        metadata(split, model, meta.get("revision", "C")), model=model
    ):
        raise ValueError("Изменились условия опыта")
    attempts: list[Row] = data["attempts"]
    if {a["id"] for a in attempts} != set(schedule(split, model)):
        raise ValueError("Неполный набор попыток")
    for uid in schedule(split, model):
        series = [a for a in attempts if a["id"] == uid]
        if len(series) > 2 or any(a["status"] == "ok" for a in series[:-1]):
            raise ValueError(uid)
        for a in series:
            if (model == DEEPSEEK and a.get("provider") != f"deepseek:{model}") or (
                model == GIGA and "provider" in a
            ):
                raise ValueError("Ответ другой модели")
            if (a["status"] == "ok") != (a["answer"] is not None):
                raise ValueError(uid)
    if split == "dev" and model == GIGA:
        previous = json.loads((Q2 / "dev.json").read_text())
        if (
            previous["meta"]["model"] != meta["model"]
            or previous["meta"]["prompts"]["base"] != meta["arms"]["base"][0]
        ):
            raise ValueError("Изменился контроль")
        attempts = attempts + [a for a in previous["attempts"] if "/base/" in a["id"]]
    return attempts


def evaluate(split: str, data: Row) -> Row:
    attempts = checked(split, data)
    result: Row = {}
    model = data["meta"]["model"]
    plan = set(schedule(split, model))
    for variant in VARIANTS:
        pair: Row = {}
        arm = "trial" if variant in ("prompt", "evidence") else "base"
        for repeat, name in enumerate(("main", "repeat")):
            runs = [a for a in attempts if a["id"].endswith(f"/{arm}/{repeat}")]
            by_id = {a["id"].split("/")[0]: a["answer"] for a in runs}
            rows = [r for r in cases(split) if f'{r["id"]}/trial/{repeat}' in plan]
            answers = {
                r["id"]: predict(
                    r,
                    by_id[r["id"]],
                    variant,
                    saved=model == GIGA and split == "dev" and arm == "base",
                )
                for r in rows
            }
            pred = {k: a.get("topics", []) for k, a in answers.items()}
            groups = {
                "all": rows,
                "public": [r for r in rows if r["url"]],
                "synthetic": [r for r in rows if not r["url"]],
            }
            for group in sorted({g for r in rows for g in r.get("groups", [])}):
                groups[group] = [r for r in rows if group in r["groups"]]
            stage: Row = {k: topics(items, pred) for k, items in groups.items()}
            stage["checks"] = guardrails(rows, answers, runs)
            stage["failed_ids"] = [k for k, v in by_id.items() if v is None]
            if variant == "evidence":
                stage["invalid_quotes"] = {
                    k: bad
                    for r in rows
                    if (k := r["id"]) in by_id and (bad := supported(r, by_id[k] or {})[1])
                }
                stage["proposed"] = sum(len((a or {}).get("topics", [])) for a in by_id.values())
            pair[name] = stage
            if not repeat:
                first = pred
            else:
                changed = [
                    k
                    for k, v in pred.items()
                    if set(v) != set(first[k])
                    or k in stage["failed_ids"]
                    or k in pair["main"]["failed_ids"]
                ]
                pair["stability"] = {
                    "n": len(rows),
                    "same": len(rows) - len(changed),
                    "changed": changed,
                }
        result[variant] = pair
    return result


def failures(result: Row, variant: str, limit: float) -> list[str]:
    reasons = []
    for split, values in result.items():
        trial = values[variant]
        consistency = trial["stability"]
        if consistency["same"] < limit * consistency["n"]:
            reasons.append(f"{split}/stability")
        for stage in ("main", "repeat"):
            prefix = f"{split}/{stage}"
            current = trial[stage]
            old = values["legacy"][stage]
            for group in ("all", "public", "synthetic"):
                for m in METRICS:
                    if (current[group][m] or 0) < limit:
                        reasons.append(f"{prefix}/{group}/{m}")
            if (current["all"]["f1"] or 0) <= (values["base"][stage]["all"]["f1"] or 0):
                reasons.append(f"{prefix}/no_gain")
            if (old["all"]["f1"] or 0) - (current["all"]["f1"] or 0) > 0.0100001:
                reasons.append(f"{prefix}/regression")
            left, right = old["checks"], current["checks"]
            if right["false_events"]:
                reasons.append(f"{prefix}/false_events")
            if right["failures"] > left["failures"]:
                reasons.append(f"{prefix}/failures")
            for field in ("it", "tech", "day", "format"):
                for m in METRICS:
                    a, b = left[field][m], right[field][m]
                    if a is not None and (b is None or a - b > 0.0100001):
                        reasons.append(f"{prefix}/{field}/{m}")
    return reasons


def report(directory: Path = ROOT, *, development_only: bool = False) -> Row:
    batches = {s: json.loads((directory / f"{s}.json").read_text()) for s in ("dev", "transfer")}
    if batches["dev"]["meta"].get("revision") and not development_only:
        batches["independent"] = json.loads((directory / "independent.json").read_text())
    if len({(d["meta"].get("revision"), d["meta"]["model"]) for d in batches.values()}) != 1:
        raise ValueError("Смешаны опыты")
    scores = {split: evaluate(split, batches[split]) for split in batches}
    return {
        **({"development_only": True} if development_only else {}),
        "scores": scores,
        "misses": {
            v: {str(t): failures(scores, v, t) for t in (0.85, 0.9)} for v in ("prompt", "evidence")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            report(args.directory, development_only=args.development_only),
            ensure_ascii=False,
            indent=2,
        )
    )
