"""Validate completed copies and list disagreements without reading predictions."""

import argparse
import csv
from pathlib import Path

from eval.audit.data import HOME


def read(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, delimiter=";")
        next(rows)
        result = {}
        for row in rows:
            if len(row) != 8 or row[0] in result:
                raise ValueError(f"Строка {rows.line_num}")
            result[row[0]] = row[1:]
        return result


def fields(value: str) -> list[str]:
    return [v.strip() for v in value.split("|") if v.strip()]


def validate(template: dict[str, list[str]], filled: dict[str, list[str]]) -> None:
    if filled.keys() != template.keys():
        raise ValueError("Изменился набор кодов")
    for key, (title, text, flag, subjects, quotes, topics, note) in filled.items():
        if [title, text] != template[key][:2] or flag not in ("да", "нет", "спорно"):
            raise ValueError(key)
        parts = fields(subjects)
        spans = fields(quotes)
        if flag == "спорно" and not note.strip():
            raise ValueError(key)
        if flag == "да" and (not parts or len(parts) != len(spans) or not fields(topics)):
            raise ValueError(key)
        if flag == "нет" and any([parts, spans, fields(topics)]):
            raise ValueError(key)
        if any(q not in title and q not in text for q in spans):
            raise ValueError(key)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["development", "test", "museum", "first"])
    p.add_argument("copies", nargs="+", type=Path)
    args = p.parse_args()
    template = read(HOME / (args.split + ".csv"))
    copies = [read(path) for path in args.copies]
    for answers in copies:
        validate(template, answers)
    for key in template:
        votes = {
            (x[key][2], frozenset(fields(x[key][3])), frozenset(fields(x[key][5]))) for x in copies
        }
        if len(votes) > 1 or any(v[0] == "спорно" for v in votes):
            print(key)


if __name__ == "__main__":
    main()
