"""Приёмка определения тем. Повторы и разные источники проверяем по отдельности."""

import json
import random
from typing import Any

from eval.topics.live import PAIRED, ROOT, SPLITS, dataset, schedule
from eval.topics.metrics import Row, report

LIMIT = 0.85
ORIGINAL_LIMIT = 0.90
METRICS = ("precision", "recall", "f1")


def misses(table: Row, name: str, limit: float = LIMIT) -> list[str]:
    reasons: list[str] = []
    for suffix in ("", "_public", "_synthetic"):
        for metric in METRICS:
            if (table[name + suffix][metric] or 0.0) < limit:
                reasons.append(f"{name}{suffix}/{metric}")
    return reasons


def check(data: Row, name: str, limit: float = LIMIT) -> list[str]:
    reasons: list[str] = []
    for stage in ("main", "repeat"):
        table = data[stage]
        reasons.extend(f"{stage}/{r}" for r in misses(table, name, limit))
        if stage == "main" and table[name]["f1"] <= table["base"]["f1"]:
            reasons.append("main/no_gain")
        if name.startswith("prompt") or name in ("recovered", "canonical", "focus"):
            before, after = (
                table["base_checks"],
                table[
                    "recovered_checks"
                    if name in ("recovered", "canonical", "focus")
                    else "prompt_checks"
                ],
            )
            for field in ("it", "format", "day", "tech"):
                for metric in METRICS:
                    left, right = before[field][metric], after[field][metric]
                    if left is not None and (right is None or left - right > 0.0100001):
                        reasons.append(f"{stage}/{field}/{metric}")
            for counter in ("failures", "unknown_usage"):
                if after[counter] > before[counter]:
                    reasons.append(f"{stage}/{counter}")
            for field in ("missing_summary", "extra_tech_in_summary", "false_events"):
                if set(after[field]) - set(before[field]):
                    reasons.append(f"{stage}/{field}")
            if after["p95"] > before["p95"] * 1.1:
                reasons.append(f"{stage}/p95")
            if sum(after["tokens"]) > sum(before["tokens"]) * 1.1:
                reasons.append(f"{stage}/tokens")
    return reasons


def paired_interval(split: str, table: Row, name: str) -> list[float]:
    """Парный бутстрап разницы F1. Единица выборки — карточка первого прогона."""
    rows = json.loads(dataset(split).read_text())[split]

    def counts(row: Row, variant: str) -> tuple[int, int, int]:
        err = table[variant]["errors"].get(row["id"], {})
        fn = len(err.get("missing", []))
        return len(row["topics"]) - fn, len(err.get("extra", [])), fn

    control = [counts(r, "base") for r in rows]
    trial = [counts(r, name) for r in rows]
    rng = random.Random(310)

    def f1(vals: list[tuple[int, int, int]], indices: list[int]) -> float:
        tp, fp, fn = map(sum, zip(*(vals[i] for i in indices), strict=True))
        return 2 * tp / max(1, 2 * tp + fp + fn)

    deltas = []
    for _ in range(2000):
        indices = rng.choices(range(len(rows)), k=len(rows))
        deltas.append(f1(trial, indices) - f1(control, indices))
    deltas.sort()
    return [round(deltas[i], 4) for i in (49, 1949)]


def stability(split: str, data: Row, name: str) -> Row:
    """Совпадение тем между двумя реальными ответами, отдельно от точности."""
    rows = json.loads(dataset(split).read_text())[split]
    repeated = {key for key, arm, n in schedule(split) if arm == "base" and n == 1}

    def prediction(row: Row, stage: str) -> set[str]:
        error = data[stage][name]["errors"].get(row["id"], {})
        return (set(row["topics"]) - set(error.get("missing", []))) | set(error.get("extra", []))

    changed = [
        r["id"]
        for r in rows
        if r["id"] in repeated and prediction(r, "main") != prediction(r, "repeat")
    ]
    return {"n": len(repeated), "same": len(repeated) - len(changed), "changed": changed}


def assess(split: str) -> dict[str, Any]:
    data = report(ROOT / f"{split}.json")
    variants = ["base_local", "specific", "subject", "recovered", "canonical", "focus"]
    if split in PAIRED:
        variants.extend(["prompt", "prompt_local"])
    data["stability"] = {name: stability(split, data, name) for name in ["base", *variants]}
    data["review"] = {}
    for name in variants:
        interval = paired_interval(split, data["main"], name)
        extra = ["main/uncertain_gain"] if interval[0] <= 0 else []
        data["review"][name] = {
            "misses": check(data, name) + extra,
            "misses_at_90": check(data, name, ORIGINAL_LIMIT) + extra,
            "delta_f1_95": interval,
        }
    return data


def all_results() -> Row:
    return {s: assess(s) for s in SPLITS}


if __name__ == "__main__":
    print(json.dumps(all_results(), indent=2, ensure_ascii=False))
