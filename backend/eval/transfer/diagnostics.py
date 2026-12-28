"""Дополнительные измерения Q2R без изменения критериев приёмки."""

import argparse
import json
import random
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

from eval.topics.metrics import topics
from eval.transfer.live import ROOT, Row, cases
from eval.transfer.score import VARIANTS, checked, evaluate


def interval(rows: list[Row], a: Row, b: Row) -> list[float]:
    """Парная разность микро-F1 по карточкам одного прохода. Повторы не объединяем."""

    def counts(row: Row, table: Row) -> tuple[int, int, int]:
        err = table["errors"].get(row["id"], {})
        fn = len(err.get("missing", []))
        return len(row["topics"]) - fn, len(err.get("extra", [])), fn

    def score(batch: list[tuple[int, int, int]]) -> float:
        tp, fp, fn = map(sum, zip(*batch, strict=True))
        return 2 * tp / max(1, 2 * tp + fp + fn)

    rng = random.Random(310)
    pairs = [(counts(r, a), counts(r, b)) for r in rows]
    deltas = []
    for _ in range(2000):
        before, after = zip(*rng.choices(pairs, k=len(rows)), strict=True)
        deltas.append(score(list(after)) - score(list(before)))
    deltas.sort()
    return [round(deltas[i], 4) for i in (49, 1949)]


def cost(runs: list[Row]) -> Row:
    times = sorted(a["seconds"] for a in runs)
    return {
        "attempts": len(runs),
        "status": dict(Counter(a["status"] for a in runs)),
        "missing_usage": sum(None in a["tokens"] for a in runs),
        "tokens": [sum(a["tokens"][i] or 0 for a in runs) for i in range(2)],
        "p50": round(median(times), 4),
        "p95": times[ceil(len(times) * 0.95) - 1],
    }


def diagnose(data: Row) -> Row:
    split = data["meta"]["split"]
    if split not in ("transfer", "independent"):
        raise ValueError(split)
    rows = cases(split)
    attempts = checked(split, data)
    results = evaluate(split, data)
    out: Row = {
        "cost": {
            arm: cost([a for a in attempts if a["id"].split("/")[1] == arm])
            for arm in ("base", "trial")
        }
    }
    for n, name in enumerate(("main", "repeat")):
        raw = {
            a["id"].split("/")[0]: (a["answer"] or {}).get("topics", [])
            for a in attempts
            if a["id"].endswith(f"/base/{n}")
        }
        tables = {v: results[v][name]["all"] for v in VARIANTS}
        previous = tables["canonical"]["errors"]
        legacy = tables["legacy"]["errors"]
        out[name] = {
            "v5_before_validation": topics(rows, raw),
            "legacy_changes": [
                r["id"] for r in rows if previous.get(r["id"]) != legacy.get(r["id"])
            ],
            "delta_f1_95": {
                f"{a}_to_{b}": interval(rows, tables[a], tables[b])
                for a, b in (
                    ("base", "legacy"),
                    ("base", "prompt"),
                    ("legacy", "prompt"),
                    ("prompt", "evidence"),
                )
            },
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, nargs="?", default=ROOT / "transfer.json")
    print(
        json.dumps(
            diagnose(json.loads(parser.parse_args().data.read_text())), ensure_ascii=False, indent=2
        )
    )
