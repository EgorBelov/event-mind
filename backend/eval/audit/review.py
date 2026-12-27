"""Полная слепая разметка маленького каталога. Пустая ячейка не равна нулю."""

import argparse
import asyncio
import csv
import json
import random
from pathlib import Path
from statistics import mean
from typing import Any

from eval.audit.collect import CASES
from eval.real.data import CorpusEvent, Persona
from eval.real.highload import sample
from eval.real.minilm import MiniLM
from eval.real.stats import cohen_kappa, ndcg_at_k, recall_at_k
from eval.real.systems import EmbeddingSystem, LexicalSystem, System, event_features, event_text
from eventmind.domain.recommender.intent import rank_intent
from eventmind.domain.recommender.scoring import UserContext

ROOT = CASES.parent
QUESTIONS = [
    "Хочу перенести рабочую базу PostgreSQL на другую систему и понять риски.",
    "Как сменить хранилище данных без потери записей?",
    "Хочу понять, как снизить риск заражения приложения при сборке.",
    "Нужны практические способы защиты контейнеров в Kubernetes.",
    "Изучаю Python. Хочу пообщаться с сообществом разработчиков этого языка.",
    "Как поручить программе ответы на обращения в службу поддержки?",
    "Ищу практику по созданию мобильных приложений для iOS.",
    "Как рисовать персонажей для игр на планшете?",
]
COLUMNS = ["Задача", "Событие", "Источник", "Оценка от 0 до 3", "Комментарий"]
Labels = dict[tuple[str, str], int]


async def prepare(html: Path, model: Path, output: Path) -> None:
    data = json.loads(CASES.read_text())
    events: list[CorpusEvent] = []
    for split in ("dev", "test"):
        features = json.loads((ROOT / f"{split}.json").read_text())["answers"]
        for key, title, text, url, _ in data[split]["events"]:
            if url and features[key]["is_event"]:
                events.append(
                    CorpusEvent(
                        len(events) + 1, title, text, topics=features[key]["topics"], source_url=url
                    )
                )
    talks = sample(html.read_text(), year=2025).events
    frozen = json.loads((ROOT.parent / "data/highload2025_features.json").read_text())["events"]
    for event in talks:
        if event.id in {15898, 16128, 16279, 16360, 16372}:
            event.topics = frozen[str(event.id)]["topics"]
            events.append(event)
    if len(events) != 10:
        raise ValueError("Каталог изменился")
    personas = [Persona(str(i), q) for i, q in enumerate(QUESTIONS)]
    encoder = MiniLM(model)
    docs = dict(
        zip(
            [e.id for e in events],
            await encoder.encode([event_text(e) for e in events]),
            strict=True,
        )
    )
    queries = dict(zip([p.id for p in personas], await encoder.encode(QUESTIONS), strict=True))
    systems: list[System] = [
        LexicalSystem(events, kind="bm25"),
        EmbeddingSystem("minilm", events, queries, docs),
    ]
    ranks = {s.name: [s.rank(p, 5) for p in personas] for s in systems}
    features_list = [event_features(e, docs[e.id]) for e in events]
    for name, user in [
        ("new_topic", UserContext()),
        ("old_profile", UserContext(topics={"ai_ml"}, topic_weights={"ai_ml": 3})),
    ]:
        ranks[name] = [list(rank_intent(user, features_list, queries[p.id]))[:5] for p in personas]
    catalog = {e.id: [e.title, e.source_url] for e in events}
    report = {"questions": QUESTIONS, "catalog": catalog, "rankings": ranks}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2))


def sheet(report: dict[str, Any], dest: Path, seed: int) -> None:
    rng = random.Random(seed)
    with dest.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(COLUMNS)
        for q in rng.sample(report["questions"], len(report["questions"])):
            events = list(report["catalog"].values())
            rng.shuffle(events)
            writer.writerows([q, title, url, "", ""] for title, url in events)


def read(report: dict[str, Any], path: Path) -> Labels:
    expected = {
        (q, url): title for q in report["questions"] for title, url in report["catalog"].values()
    }
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, delimiter=";")
        if next(rows, None) != COLUMNS:
            raise ValueError("Проверьте заголовок и разделитель")
        for q, title, url, grade, _ in rows:
            key = (q, url)
            if expected.get(key) != title or key in labels or grade not in {"0", "1", "2", "3"}:
                raise ValueError(f"Проверьте строку {rows.line_num}")
            labels[key] = int(grade)
    if labels.keys() != expected.keys():
        raise ValueError("Пропущены пары")
    return labels


def evaluate(report: dict[str, Any], labels: Labels) -> dict[str, Any]:
    results = {}
    for name, orders in report["rankings"].items():
        scores: list[tuple[float, float, int]] = []
        empty = []
        for q, order in zip(report["questions"], orders, strict=True):
            rels = {int(i): labels[q, url] for i, (_, url) in report["catalog"].items()}
            if len(set(order)) != len(order) or not set(order) <= rels.keys():
                raise ValueError("Некорректная выдача")
            recall = recall_at_k(order, rels, 5)
            if recall is None:
                empty.append(int(not order))
                continue
            scores.append(
                (ndcg_at_k(order, rels, 5) or 0.0, recall, int(bool(order) and rels[order[0]] >= 2))
            )
        results[name] = {
            "answered_tasks": len(scores),
            "ndcg5_recall5_first": [mean(col) for col in zip(*scores, strict=True)]
            if scores
            else None,
            "no_match": len(empty),
            "correct_empty": mean(empty) if empty else None,
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "sheets", "score"])
    parser.add_argument("report", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        asyncio.run(prepare(args.first, args.second, args.report))
    else:
        report = json.loads(args.report.read_text())
        if args.mode == "sheets":
            sheet(report, args.first, 110)
            sheet(report, args.second, 527)
        else:
            a, b = read(report, args.first), read(report, args.second)
            print(
                json.dumps(
                    {
                        "weighted_kappa": cohen_kappa(
                            list(a.values()), [b[k] for k in a], categories=range(4), quadratic=True
                        ),
                        "first": evaluate(report, a),
                        "second": evaluate(report, b),
                    },
                    indent=2,
                )
            )
