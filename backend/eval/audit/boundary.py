"""Generate a small, unlabelled second-review sample from development only."""

import csv
import json

from eval.audit.data import HOME, ROOT, digest
from eval.audit.human import inputs, references
from eval.transfer.teaching import folds


def main() -> None:
    human = references()
    old = json.loads((ROOT / "provisional.json").read_text())["rows"]
    changed = {k for k, r in human.items() if old[k]["it"] != r["it"]}
    cases = json.loads((ROOT / "cascade.json").read_text())["real"]["recovered"]
    changed.update(k for batch in cases for k in batch)
    pool = inputs() + [r for f in folds() for r in f if r["url"]]

    selected = [r for r in pool if r["id"] in changed]
    selected.extend(sorted([r for r in pool if r["id"] not in changed], key=rank)[: len(changed)])
    with (HOME / "boundary.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(
            [
                "Код",
                "Название",
                "Описание",
                "ИТ-программа (да/нет/спорно)",
                "Что изучают",
                "Дословная опора",
                "Рубрики через |",
                "Какого контекста не хватает",
            ]
        )
        for r in sorted(selected, key=rank):
            writer.writerow(
                [
                    rank(r)[:12],
                    *[
                        ("'" + s if s.startswith(("=", "+", "-", "@")) else s)
                        for s in [r["title"], r["text"]]
                    ],
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )


def rank(r: dict[str, object]) -> str:
    return digest("review2" + str(r["id"]))


if __name__ == "__main__":
    main()
