"""Второй тур разметки после самостоятельной оценки анонсов. Только для стенда."""

import argparse
import csv
import json
import random
from pathlib import Path

from eval.transfer.live import ROOT, cases
from eval.transfer.score import checked
from eventmind.domain.events.labels import topic

# Только подписи в формах для людей. Не участвуют в запросах, кодировании и оценке.
_LABELS = {
    "accessibility": "Цифровая доступность",
    "algorithms": "Алгоритмы",
    "embedded": "Встраиваемые системы",
    "networking": "Компьютерные сети",
    "linux_desktop": "Настольная среда Linux",
    "linux_distribution": "Дистрибутивы Linux",
    "observability": "Наблюдаемость систем",
    "programming_languages": "Языки программирования",
    "sustainability": "Устойчивое развитие",
}


def proposals() -> list[tuple[str, str, str, str]]:
    rows = set()
    for split in ("transfer", "independent"):
        data = json.loads((ROOT / "d2" / f"{split}.json").read_text())
        index = {r["id"]: r for r in cases(split)}
        for a in checked(split, data):
            key, arm, _ = a["id"].split("/")
            if arm != "trial" or not a["answer"]:
                continue
            announcement = index[key]
            raw = a["answer"]
            quotes = raw["topic_evidence"]
            for i, code in enumerate(raw["topics"]):
                fragment = quotes[i] if i < len(quotes) else ""
                label = _LABELS.get(code) or topic(code)
                rows.add((announcement["title"], announcement["text"], label, fragment))
    return sorted(rows)


def prepare_quotes(dest: Path) -> None:
    dest.mkdir(exist_ok=True, parents=True)
    records = proposals()
    for name, seed in (("A", 901), ("B", 902)):
        shuffled = records.copy()
        random.Random(seed).shuffle(shuffled)
        with (dest / f"quotes-{name}.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(
                [
                    "Номер",
                    "Название",
                    "Анонс",
                    "Предложенная тема",
                    "Предложенный фрагмент",
                    "Роль темы",
                    "Фрагмент подтверждает тему?",
                    "Комментарий",
                ]
            )
            for i, record in enumerate(shuffled, 1):
                writer.writerow([i, *record, "", "", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    prepare_quotes(parser.parse_args().directory)
