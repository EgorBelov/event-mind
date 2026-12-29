"""Офлайн-сверка расходов, повторного использования и отказов по версиям."""

import json
from collections import Counter
from pathlib import Path
from statistics import median

from eval.transfer.live import Row
from eval.transfer.semantic_io import DIR, cost, digest


def ledger(home: Path = DIR) -> Row:
    sent: Row = {}
    done: Row = {}
    for line in (home / "calls.jsonl").read_text().splitlines():
        item = json.loads(line)
        key = item["key"]
        table = done if "status" in item else sent
        if key in table:
            raise ValueError("Повторная отправка или ответ")
        table[key] = item
    if done.keys() - sent.keys():
        raise ValueError("Нет намерения отправки")
    versions: Row = {}
    name = "s0000"
    seen = set()
    for i, line in enumerate((home / "requests.jsonl").read_text().splitlines()):
        req = json.loads(line)
        key = req["key"]
        spec = {k: req[k] for k in ("role", "system", "schema", "repeat")}
        if digest([spec, req["user"]]) != key.split("/")[-1]:
            raise ValueError("Изменился запрос")
        if key not in sent or key in seen:
            continue
        seen.add(key)
        if req["role"] == "editor":
            name = key.split("/")[2]
        name = req.get("version", name)
        data = versions.setdefault(
            name,
            {
                "calls": Counter(),
                "tokens": [0, 0],
                "failures": [],
                "upper_micro_cny": 0,
                "seconds": [],
            },
        )
        data["calls"][req["role"]] += 1
        if key in done:
            v = done[key]
            data["upper_micro_cny"] += cost(v, req.get("multiplier", 1 if i < 417 else 2))
            if v["status"] != "ok":
                data["failures"].append(key)
            for n, t in enumerate(v["tokens"]):
                data["tokens"][n] += t or 0
            data["seconds"].append(v["seconds"])
    if seen != sent.keys():
        raise ValueError("Неполный журнал")
    for data in versions.values():
        times = data.pop("seconds")
        data["median_seconds"] = median(times) if times else None
    return {
        "versions": versions,
        "calls": len(sent),
        "pending": sorted(sent.keys() - done.keys()),
        "tokens": [sum(v["tokens"][n] for v in versions.values()) for n in (0, 1)],
        "upper_micro_cny": sum(v["upper_micro_cny"] for v in versions.values()),
    }


def blind(home: Path = DIR) -> None:
    """Без предсказаний, подсказок и выбора только удачных примеров."""
    import csv

    rows = json.loads((home.parent / "external.json").read_text())
    with (home / "blind.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(
            [
                "Номер",
                "Название",
                "Анонс",
                "Источник",
                "Есть техническая программа?",
                "Самостоятельные предметы",
                "Результаты или вопросы",
                "Цитаты из анонса",
                "Какие средства только используются?",
                "Области каталога",
                "Что вызывает сомнения?",
            ]
        )
        for i, row in enumerate(sorted(rows, key=lambda r: digest(r["text"])), 1):
            writer.writerow([i, row["title"], row["text"], row["url"]] + [""] * 7)


def comparison(home: Path = DIR) -> None:
    import csv

    data = json.loads((home / "state.json").read_text())
    with (home / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(
            [
                "Версия",
                "Выборка",
                "Прогон",
                "Этап",
                "Анонсы",
                "Точность",
                "Полнота",
                "F1",
                "Устойчивость",
                "Верные",
                "Лишние",
                "Пропущенные",
                "Ложные допуски всего",
                "Медиана времени, с",
            ]
        )
        for item in data["history"]:
            name = item["name"]
            for path in sorted(home.glob(f"{name}-*.json")):
                if path.stem.endswith(("-frozen", "-idea")):
                    continue
                report = json.loads(path.read_text())
                for n, m in enumerate(report["metrics"]):
                    for s, title in [
                        ("D2", "Контроль"),
                        ("extract", "Содержание"),
                        ("isolated", "Рубрики на готовом содержании"),
                        ("final", "Итог"),
                    ]:
                        if (
                            s == "D2"
                            and name != "s0000"
                            and (home / path.name.replace(name, "s0000")).exists()
                        ):
                            continue
                        checks = report["details"][n].get(s, {}).get("checks", {})
                        for g, group in [
                            ("public", "Реальные"),
                            ("synthetic", "Синтетические"),
                            ("all", "Все"),
                        ]:
                            v = m[s][g]
                            values = [
                                v["precision"],
                                v["recall"],
                                v["f1"],
                                report["stability"][s][g],
                                v["tp"],
                                v["fp"],
                                v["fn"],
                                len(checks["false_events"]) if checks else None,
                                checks.get("median"),
                            ]
                            writer.writerow(
                                [
                                    name if s != "D2" else s,
                                    path.stem.split("-", 1)[1],
                                    n + 1,
                                    title,
                                    group,
                                ]
                                + [
                                    str(x).replace(".", ",") if x is not None else ""
                                    for x in values
                                ]
                            )


def decisions(home: Path = DIR) -> Row:
    from eval.transfer.optimizer import guard
    from eval.transfer.semantic_loop import load, rank

    reasons: Row = {}
    for item in load(home / "state.json")["history"]:
        parent = item["parent"]
        if not parent or item["accepted"] or "split" not in item:
            continue
        name, split = item["name"], item["split"]
        previous = home / f"{parent}-{split}.json"
        if not previous.exists():
            reasons[name] = ["earlier_split"]
            continue
        a, b = load(home / f"{name}-{split}.json"), load(previous)
        why = []
        if "failure" in a["reasons"]:
            why.append("failure")
        for n, (x, y) in enumerate(zip(a["details"], b["details"], strict=True)):
            why.extend(f"{n}/{e}" for e in guard(x["final"], y["final"]) if e != "false_events")
            if len(x["final"]["checks"]["false_events"]) > len(
                y["final"]["checks"]["false_events"]
            ):
                why.append(f"{n}/false_events")
            for stage in ("extract", "isolated", "final"):
                if (a["metrics"][n][stage]["all"]["f1"] or 0) < (
                    b["metrics"][n][stage]["all"]["f1"] or 0
                ) - 0.01:
                    why.append(f"{n}/{stage}/f1")
        if rank(a) <= rank(b):
            why.append("rank")
        reasons[name] = why
    return reasons


if __name__ == "__main__":
    print(
        json.dumps(
            {**ledger(), "rejected_against_parent": decisions()}, ensure_ascii=False, indent=2
        )
    )
