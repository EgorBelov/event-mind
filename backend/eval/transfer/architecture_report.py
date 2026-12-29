"""Сводка с отсевом и повторными предложениями. Только открытая разработка."""

import csv
import json

from eval.transfer.iterate import save
from eval.transfer.live import ROOT, Row, cases
from eval.transfer.semantic_audit import interval, outcomes
from eval.transfer.semantic_io import DIR
from eval.transfer.semantic_loop import load
from eval.transfer.semantic_report import ledger


def overview() -> None:
    data = load(DIR / "research.json")
    rows = load(ROOT / "external.json") + cases("transfer")
    public = [r for r in rows if r["url"]]
    votes = outcomes(DIR)
    costs = ledger()
    save(DIR / "cost.json", costs)
    sensitivity: Row = {}
    seen: dict[tuple[str, str | None], str] = {}
    variants = {"D2": "D2", "s0023": "s0023", "tree": "tree"}
    with (DIR / "architectures.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(
            [
                "Версия",
                "Метод",
                "Повтор инструкции",
                "Прогон",
                "Этап",
                "Группа",
                "Точность",
                "Полнота",
                "F1",
                "Устойчивость",
                "Ложные допуски",
                "Медиана, с",
                "Вход",
                "Выход",
                "Ошибки",
            ]
        )
        for h in data["history"]:
            variants[h["name"]] = h["method"]
        for name, method in variants.items():
            source = "s0023" if name == "D2" else name
            variant = load(DIR / f"{source}.json")
            key = (method, variant.get("instruction"))
            duplicate = seen.get(key, "")
            seen.setdefault(key, name)
            r = load(DIR / f"{source}-wide.json")
            stage = "D2" if name == "D2" else "final"
            sensitivity[name] = [interval(public, d["pred"][stage], votes) for d in r["details"]]
            for i, m in enumerate(r["metrics"]):
                c = r["details"][i][stage]["checks"]
                for s in m:
                    if (s == "D2") != (name == "D2"):
                        continue
                    for g in ("public", "synthetic", "all"):
                        a = m[s][g]
                        writer.writerow(
                            [
                                name,
                                method,
                                duplicate,
                                i + 1,
                                s,
                                g,
                                a["precision"],
                                a["recall"],
                                a["f1"],
                                r["stability"][s].get(g, ""),
                                len(c["false_events"]) if s == stage else "",
                                c["median"] if s == stage else "",
                                *(c["tokens"] if s == stage else ["", ""]),
                                json.dumps(m[s]["errors"], ensure_ascii=False),
                            ]
                        )
    save(
        DIR / "wide-sensitivity.json",
        {
            "conflicts": [list(p) for p in sorted(votes) if len(votes[p]) > 1],
            "intervals": sensitivity,
        },
    )
    with (DIR / "wide-blind.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(
            [
                "Название",
                "Текст",
                "Источник",
                "Техническое событие?",
                "Предметы",
                "Дословные цитаты",
                "Самостоятельные дисциплины",
                "Допустимый уровень детализации",
                "Спорные места",
            ]
        )
        for row in sorted(public, key=lambda r: r["title"]):
            writer.writerow([row["title"], row["text"], row["url"]] + [""] * 6)


if __name__ == "__main__":
    overview()
