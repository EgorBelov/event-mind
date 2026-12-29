"""Сводка с отсевом и повторными предложениями. Только открытая разработка."""

import csv
import json

from eval.transfer.iterate import save
from eval.transfer.live import ROOT, Row, cases
from eval.transfer.semantic_audit import interval, outcomes
from eval.transfer.semantic_io import DIR
from eval.transfer.semantic_loop import load
from eval.transfer.semantic_report import ledger


def uncertainty(public: list[Row]) -> None:
    data = load(DIR / "ambiguity.json")
    result: Row = {
        "changed": [],
        "rejected": [],
        "unstable_reference": [],
        "meaning_disputed": [],
        "accepted_despite_mismatch": {},
        "scope": {},
    }
    for k, item in data.items():
        a, b = item["opinions"]
        if sorted(a["acceptable"]) != sorted(b["acceptable"]):
            result["changed"].append(k)
        accepted = sum(item["origin"]["reference"] in x["acceptable"] for x in (a, b))
        if accepted < 2:
            result["rejected" if not accepted else "unstable_reference"].append(k)
        if not (a["meaning_supported"] and b["meaning_supported"]):
            result["meaning_disputed"].append(k)
        for tag, pred in item["origin"].items():
            if tag == "reference":
                continue
            name, stage, n = tag.split("/")
            m = load(DIR / f"{name}-wide.json")["metrics"][int(n)][stage]
            if k not in m["errors"]:
                continue
            for key, field in [
                ("accepted_despite_mismatch", "acceptable"),
                ("scope", "alternative_scope"),
            ]:
                if all(pred in x[field] for x in (a, b)):
                    result[key].setdefault(k, []).append(tag)
    save(DIR / "uncertainty.json", result)
    with (DIR / "scope-blind.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(
            [
                "Название",
                "Текст",
                "Источник",
                "Техническое мероприятие?",
                "Самостоятельные темы",
                "Что только использовано?",
                "Допустимые обобщения",
                "Цитаты",
            ]
        )
        for row in sorted(public, key=lambda r: r["title"]):
            if row["id"] in result["rejected"] + result["unstable_reference"]:
                writer.writerow([row["title"], row["text"], row["url"]] + [""] * 5)


def overview() -> None:
    data = load(DIR / "research.json")
    rows = load(ROOT / "external.json") + cases("transfer")
    public = [r for r in rows if r["url"]]
    if (DIR / "ambiguity.json").exists():
        uncertainty(public)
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
