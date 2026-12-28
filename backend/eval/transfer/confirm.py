"""Проверка двух полных проходов. Резерв открывается только после фиксации кандидата."""

import json

from eval.transfer.iterate import measure
from eval.transfer.live import ROOT, Row, cases
from eval.transfer.optimizer import BASE, GROUPS, control, floor, guard, locked
from eval.transfer.score import predict
from eval.transfer.search_io import HOME, Journal, Pause


def stability(rows: list[Row], passes: list[list[Row]]) -> dict[str, float]:
    predictions = []
    for run in passes:
        raw = {a["id"].split("/")[0]: a["answer"] for a in run}
        predictions.append(
            {
                r["id"]: set(predict(r, raw[r["id"]], "prompt").get("topics", []))
                if raw[r["id"]]
                else None
                for r in rows
            }
        )
    a, b = predictions
    result = {}
    for group in GROUPS:
        keys = [r["id"] for r in rows if group == "all" or bool(r["url"]) == (group == "public")]
        result[group] = (
            sum(a[k] is not None and a[k] == b[k] for k in keys) / len(keys) if keys else 0.0
        )
    return result


async def check(j: Journal, name: str, spec: Row, split: str, rows: list[Row], fresh: bool) -> Row:
    reasons: list[str] = []
    runs = []
    metrics = []
    for repeat in (0, 1):
        previous = control(split, repeat) if split in ("dev", "transfer", "independent") else []
        keys = {a["id"].split("/")[0] for a in previous}
        missing = [r for r in rows if r["id"] not in keys]
        baseline = previous + await j.run("D2", BASE, missing, repeat)
        trial = await j.run(name, spec, rows, repeat)
        runs.append(trial)
        old = measure(rows, baseline)
        new = measure(rows, trial)
        metrics.append({"D2": old, "candidate": new})
        errors = floor(new) + guard(new, old)
        gain = (new["all"]["f1"] or 0) - (old["all"]["f1"] or 0)
        if old["checks"]["failures"]:
            errors.append("invalid_control")
        if gain < -0.0100001 or (fresh and gain <= 0):
            errors.append("gain")
        reasons.extend(f"{repeat}/{v}" for v in errors)
    same = stability(rows, runs)
    reasons.extend(f"stability/{k}" for k, v in same.items() if v < 0.80)
    return {"metrics": metrics, "stability": same, "reasons": reasons}


async def confirm(j: Journal, name: str, spec: Row, datasets: dict[str, list[Row]]) -> Row:
    dev = {**datasets, "dev": cases("dev")}
    reports = {s: await check(j, name, spec, s, rows, False) for s, rows in dev.items()}
    locked(HOME / f"{name}-dev.json", reports)
    if any(v["reasons"] for v in reports.values()):
        return {
            "result": "dev_failed",
            "reasons": {s: v["reasons"] for s, v in reports.items() if v["reasons"]},
        }
    locked(HOME / f"{name}-frozen.json", spec)
    number = 1 + sum(s.startswith("reserve") for s in datasets)
    split = "reserve" if number == 1 else f"reserve{number}"
    path = ROOT / f"{split}.json"
    if not path.exists():
        raise Pause("Нужен новый заранее закреплённый резерв")
    holdout = json.loads(path.read_text())
    for field in ("id", "text", "url"):
        if {r[field] for rows in dev.values() for r in rows if r[field]} & {
            r[field] for r in holdout
        }:
            raise Pause("Пересечение с разработкой")
    locked(HOME / f"{name}-inputs.json", {"rows": holdout})
    result = await check(j, name, spec, split, holdout, True)
    locked(HOME / f"{name}-validation.json", result)
    if result["reasons"]:
        datasets[split] = holdout
        return {"result": "validation_failed", "reasons": result["reasons"], "split": split}
    return {"result": "human_review", "split": split}
