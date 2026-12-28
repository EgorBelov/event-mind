"""Два порядка для независимой разметки без гипотез и ответов модели."""

import argparse
import csv
import random
from pathlib import Path

from eval.transfer.live import cases


def prepare(dest: Path, split: str = "transfer") -> None:
    dest.mkdir(exist_ok=True, parents=True)
    for who, seed in (("A", 501), ("B", 703)):
        rows = cases(split)
        random.Random(seed).shuffle(rows)
        with (dest / f"topics-{who}.csv").open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(
                [
                    "Номер",
                    "Название",
                    "Анонс",
                    "ИТ-событие (да, нет, неясно)",
                    "Самостоятельные темы",
                    "Фрагмент для каждой темы",
                    "Используемые технологии",
                    "Спорные места и пояснения",
                ]
            )
            for i, r in enumerate(rows, 1):
                writer.writerow([i, r["title"], r["text"], "", "", "", "", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--split", choices=["transfer", "independent"], default="transfer")
    args = parser.parse_args()
    prepare(args.directory, args.split)
