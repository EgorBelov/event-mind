"""Запуск сравнения на публичной программе HighLoad++."""
import argparse
import asyncio
import json
from pathlib import Path

from eval.real.extract import extract
from eval.real.highload import review_sheet, sample
from eval.real.intent import summarize_pairs
from eval.real.pilot import compare, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    live = steps.add_parser("extract", help="Обработать тексты через GigaChat, расходует квоту")
    run = steps.add_parser("compare", help="Вычислить векторы и сравнить методы локально")
    for step in (live, run):
        step.add_argument("--html", required=True, type=Path)
        step.add_argument("--features", required=True, type=Path)
    run.add_argument("--model", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    review = steps.add_parser("review", help="Подготовить слепую разметку без ответов моделей")
    review.add_argument("--html", required=True, type=Path)
    review.add_argument("--output", required=True, type=Path)
    for step in (live, run, review):
        step.add_argument("--year", type=int, choices=(2024, 2025), default=2024)
    replay = steps.add_parser("verify", help="Пересчитать показатели по сохранённым пятёркам")
    replay.add_argument("report", type=Path)
    args = parser.parse_args()
    if args.step == "verify":
        report = json.loads(args.report.read_text(encoding="utf-8"))
        targets = {k: set(v) for k, v in report["targets"].items()}
        result = summarize(targets, report["rankings"])
        if "pairs" in report or "intent" in report:
            result["intent"] = summarize_pairs(targets, report["pairs"])
        if any(report[k] != v for k, v in result.items()):
            raise ValueError("Сохранённые результаты не совпали с пересчётом")
        print(json.dumps(result, indent=2))
        return
    study = sample(args.html.read_text(encoding="utf-8"), year=args.year)
    if args.step == "review":
        review_sheet(study, args.output)
    elif args.step == "extract":
        asyncio.run(extract(study, args.features))
    else:
        asyncio.run(compare(study, args.features, args.model, args.output))


if __name__ == "__main__":
    main()
