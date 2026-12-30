"""Exploratory analysis after the baseline. No adjustment of scores or references."""

import csv
import json
from collections import Counter

from eval.audit.compare import Row, edges, evaluate
from eval.audit.data import HOME, ROOT, digest, save
from eval.transfer.retrieval import encode
from eval.transfer.score import supported
from eventmind.application.ingestion.normalizer import canonical


def main() -> None:
    rows = {r["id"]: r for r in json.loads((HOME / "pilot.json").read_text())}
    gold = json.loads((ROOT / "provisional.json").read_text())["rows"]
    predictions = json.loads((ROOT / "predictions.json").read_text())
    calls = [json.loads(line) for line in (HOME / "calls.jsonl").read_text().splitlines()]
    by_key = {tuple(c["key"].split("/")[:3]): c["answer"] or {} for c in calls if "status" in c}
    blind = []
    report: Row = {}
    for n in ("0", "1"):
        retrieved: Counter[str] = Counter()
        for k, row in rows.items():
            summary = by_key["D2", n, k].get("summary", "")
            blind.append(
                [digest("review" + k + n)[:12], row["title"], row["text"], summary, "", "", ""]
            )
            src = k.split("-")[0]
            pool = [uid for uid in rows if uid.startswith(src + "-")]
            if (
                summary
                and max(pool, key=lambda uid: float(encode(summary) @ encode(rows[uid]["text"])))
                == k
            ):
                retrieved[src] += 1
        report[n] = {"retrieved": dict(retrieved)}
        for name, role in [("D2", "D2"), ("a0036", "conditional"), ("a0058", "student")]:
            before = []
            missed: dict[str, list[str]] = {
                "filter": [],
                "empty": [],
                "quote": [],
                "postprocess": [],
            }
            for k, row in rows.items():
                raw = by_key.get((role, n, k), {})
                codes = raw.get("topics", [])
                supported_codes = codes if role == "D2" else supported(row, raw)[0]
                before.append((gold[k]["topics"], canonical(supported_codes)))
                result = predictions[name][int(n)]
                if not gold[k]["it"] or result["topics"][k]:
                    continue
                cause = (
                    "postprocess"
                    if supported_codes
                    else "quote"
                    if codes
                    else "empty"
                    if raw
                    else "filter"
                )
                missed[cause].append(k)
            report[n][name] = {"missed": missed, "before_postprocess": evaluate(before, edges())}
    save(ROOT / "diagnosis.json", report)
    if (HOME / "facts.csv").exists():
        return
    with (HOME / "facts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(
            [
                "Код",
                "Название",
                "Описание",
                "Пересказ",
                "Верно переданные предметы, шт.",
                "Пропущенные предметы, шт.",
                "Лишние или выдуманные утверждения",
            ]
        )
        for record in sorted(blind):
            writer.writerow(["'" + v if v.startswith(("=", "+", "-", "@")) else v for v in record])


if __name__ == "__main__":
    main()
