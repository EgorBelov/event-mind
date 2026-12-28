"""Слепые бланки по устойчивым расхождениям на разработке, без подсказок модели."""

import argparse
import csv
import json
import random
from pathlib import Path

from eval.transfer.live import cases
from eval.transfer.search_io import HOME


def prepare(dest: Path, version: str) -> None:
    data = json.loads((HOME / f"{version}-repeat.json").read_text())
    first, second = data[version]["all"]
    ids = set(first["public"]["errors"]) & set(second["public"]["errors"])
    items = [r for split in ("transfer", "independent") for r in cases(split) if r["id"] in ids]
    dest.mkdir(exist_ok=True, parents=True)
    for i, label in enumerate("AB"):
        random.Random(901 + i).shuffle(items)
        with (dest / f"{label}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            w = csv.writer(stream, delimiter=";", lineterminator="\n")
            w.writerow(
                [
                    "Номер",
                    "Название",
                    "Полное описание",
                    "Чему учат",
                    "Самостоятельные темы",
                    "Подтверждающие фразы",
                    "Инструменты или контекст",
                    "Другие трактовки и сомнения",
                ]
            )
            for n, r in enumerate(items, 1):
                w.writerow([n, r["title"], r["text"], "", "", "", "", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("version")
    args = parser.parse_args()
    prepare(args.directory, args.version)
