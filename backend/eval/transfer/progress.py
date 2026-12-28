"""Проверка покрытия плана до приёмки. Не оценивает качество на удобном подмножестве."""

import json
from collections import Counter

from eval.transfer.diagnostics import cost
from eval.transfer.live import ROOT, Row, cases, metadata, schedule
from eval.transfer.score import checked, evaluate, failures


def coverage(data: Row) -> Row:
    meta = data["meta"]
    if meta != dict(metadata("transfer"), model="GigaChat/GigaChat-4-708B-A41"):
        raise ValueError("Другие условия измерения")
    plan = schedule("transfer")
    attempts = data["attempts"]
    seen = Counter(a["id"] for a in attempts)
    if set(seen) - set(plan) or any(v > 2 for v in seen.values()):
        raise ValueError("Попытки вне плана")
    success = {a["id"] for a in attempts if a["status"] == "ok"}
    exhausted = [uid for uid in plan if seen[uid] == 2 and uid not in success]
    # Верхняя граница по доступности. Не смотрим на содержимое прогнозов.
    bounds: Row = {}
    rows = cases("transfer")
    for arm in ("base", "trial"):
        for n in (0, 1):
            for source, part in (("public", True), ("synthetic", False)):
                subset = [r for r in rows if bool(r["url"]) == part]
                total = sum(len(r["topics"]) for r in subset)
                lost = sum(len(r["topics"]) for r in subset if f'{r["id"]}/{arm}/{n}' in exhausted)
                bounds[f"{arm}/{n}/{source}"] = {
                    "expected": total,
                    "lost": lost,
                    "max_recall": round((total - lost) / total, 4),
                }
    return {
        "recall_ceiling": bounds,
        "planned": len(plan),
        "answered": len(success),
        "complete_pairs": sum(
            1 for uid in success if "/base/" in uid and uid.replace("/base/", "/trial/") in success
        ),
        "unattempted": sum(uid not in seen for uid in plan),
        "retry_pending": [uid for uid in plan if seen[uid] == 1 and uid not in success],
        "exhausted": exhausted,
        "cost": cost(attempts) if attempts else None,
    }


def snapshot() -> Row:
    dev = json.loads((ROOT / "dev.json").read_text())
    scores = {"dev": evaluate("dev", dev)}
    attempts = checked("dev", dev)
    return {
        "development": scores["dev"],
        "development_misses": {v: failures(scores, v, 0.85) for v in ("prompt", "evidence")},
        "development_cost": {
            arm: cost([a for a in attempts if a["id"].split("/")[1] == arm])
            for arm in ("base", "trial")
        },
        "transfer_progress": coverage(json.loads((ROOT / "transfer.json").read_text())),
    }


if __name__ == "__main__":
    print(json.dumps(snapshot(), ensure_ascii=False, indent=2))
