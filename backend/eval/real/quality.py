"""Сравнение подбора по задаче. Отдельно проверяем совпадение и смену интереса."""
from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from eval.real import event_tasks
from eval.real.data import DATA_DIR, ExtractedPersona, Persona
from eval.real.encoders import EmbeddingCache
from eval.real.extract import signature
from eval.real.highload import Study, sample
from eval.real.minilm import E5_SPEC, SPEC, E5Small, MiniLM
from eval.real.pilot import _check_vectors
from eval.real.query_prompts import EXTRA, MAX_TOKENS, PROMPTS, generate, key, protocol
from eval.real.stats import bootstrap_ci, mean, ndcg_at_k
from eval.real.systems import event_features, event_text, user_context
from eventmind.domain.recommender.intent import rank_intent
from eventmind.domain.recommender.scoring import EventFeatures, UserContext, cosine_similarity

GROUPS = ("same", "different", "new_topic")
METHODS = ("base", "penalty", "e5", *PROMPTS)
Table = dict[str, list[int]]
Targets = dict[str, set[int]]


def check_answers(data: dict[str, Any]) -> None:
    if data["meta"] != {**protocol(), "model": data["meta"]["model"]}:
        raise ValueError("Изменились условия опыта")
    for name in PROMPTS:
        answers = data["responses"].get(name, {})
        if set(answers) != set(data["meta"]["inputs"]):
            raise ValueError("Не все фразы обработаны")
        for item in answers.values():
            if not 0 < len(item["text"].strip()) <= 1000 or item["output_tokens"] >= MAX_TOKENS:
                raise ValueError("Пустой или обрезанный ответ")


def background(events: list[EventFeatures]) -> dict[int, float]:
    """Штраф за сходство со многими другими описаниями, без доступа к меткам."""
    return {
        e.id: 0.5 * mean([
            cosine_similarity(e.embedding, other.embedding)
            for other in events if other.id != e.id
        ]) for e in events
    }


def rank_tasks(
    events: list[EventFeatures], contexts: dict[str, UserContext],
    vectors: dict[str, list[float]], penalty: dict[int, float] | None = None,
    *, goals: dict[int, list[float]] | None = None,
) -> Table:
    table = {}
    for task, vector in vectors.items():
        for profile, user in contexts.items():
            ranked = rank_intent(user, events, vector)
            top = list(ranked)
            if penalty is not None:
                top.sort(key=lambda i: (penalty[i] - sum(ranked[i].values()), i))
            if goals is not None:
                # Дополнительный опыт. Пропуск по исходному порогу сохраняется.
                scores = {
                    i: sum(parts.values()) + 0.5 * (
                        cosine_similarity(vector, goals[i]) - parts["intent"]
                    ) for i, parts in ranked.items()
                }
                top.sort(key=lambda i: (-scores[i], i))
            table[f"{task}/{profile}"] = top[:5]
    return table


def metrics(targets: Targets, table: Table, mode: str) -> dict[str, Any]:
    tasks = sorted(targets)
    profiles = [task.replace("-task", "-direct") for task in tasks]
    catalog = set().union(*targets.values())
    if mode not in GROUPS or len(tasks) < 2 or len(catalog) != 5 * len(tasks) or any(
        len(targets[q]) != 5 or not q.endswith("-task") for q in tasks
    ):
        raise ValueError("Ожидались непересекающиеся секции по пять докладов")
    expected = {f"{q}/{p}" for q in tasks for p in [*profiles, "none"]}
    if table.keys() != expected:
        raise ValueError("Неполная матрица")
    hits = first = count = empty = 0
    values: list[float] = []
    for task, own in zip(tasks, profiles, strict=True):
        group = {"same": [own], "different": [p for p in profiles if p != own],
                 "new_topic": ["none"]}[mode]
        scores = []
        relevant = targets[task]
        for profile in group:
            top = table[f"{task}/{profile}"]
            if len(top) > 5 or len(top) != len(set(top)) or not set(top) <= catalog:
                raise ValueError("Некорректная подборка")
            score = ndcg_at_k(top, dict.fromkeys(relevant, 3), 5)
            assert score is not None
            scores.append(score)
            count += 1
            hits += len(relevant.intersection(top))
            first += bool(top) and top[0] in relevant
            empty += not top
        values.append(mean(scores))
    return {"ndcg5": mean(values), "per_task": values, "hits": hits,
            "first": first, "empty": empty, "cases": count}


def summary(targets: Targets, tables: dict[str, Table]) -> dict[str, Any]:
    out = {}
    for mode in GROUPS:
        results = {name: metrics(targets, table, mode) for name, table in tables.items()}
        original = results["base"]["per_task"]
        for name, result in results.items():
            if name != "base":
                diff = [a - b for a, b in zip(result["per_task"], original, strict=True)]
                result.update(delta=mean(diff), interval=list(bootstrap_ci(diff, seed=42)),
                              wins=sum(x > 1e-10 for x in diff),
                              losses=sum(x < -1e-10 for x in diff))
        out[mode] = results
    return out


def accepted_for_review(results: dict[str, Any], name: str) -> bool:
    """Условие продолжения эксперимента. Не переключает боевую модель."""
    for split in (("2025", "extra", "fresh") if name == "goals" else ("2025", "extra")):
        for mode in GROUPS:
            group = results[split][mode]
            new, old = group[name], group["base"]
            if new["empty"] > old["empty"]:
                return False
            if mode == "same":
                if new["first"] < old["first"] or new["delta"] < 0.03:
                    return False
            elif new["delta"] < -0.01:
                return False
    return True


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    results = {}
    goals = report.get("event_tasks", False)
    methods = ("base", "goals") if goals else METHODS
    splits = ("2024", "2025", "extra", "fresh") if goals else ("2024", "2025", "extra")
    for split in splits:
        block = report["samples"][split]
        if set(block["rankings"]) != set(methods):
            raise ValueError("Пропущен метод сравнения")
        targets = {k: set(v) for k, v in block["targets"].items()}
        results[split] = summary(targets, block["rankings"])
    return {
        "metrics": results,
        "review": {name: accepted_for_review(results, name) for name in methods[1:]},
    }


def _scenarios(
    study: Study, profiles: dict[str, Any], use_goals: bool,
) -> tuple[dict[str, UserContext], dict[str, list[Persona]]]:
    contexts = {"none": UserContext()}
    for p in study.personas:
        if p.id.endswith("-direct"):
            extracted = ExtractedPersona(id=p.id, **profiles[p.id])
            contexts[p.id] = user_context(p, extracted, None)
    tasks = [p for p in study.personas if p.id.endswith("-task")]
    groups = {str(study.year): tasks}
    if study.year == 2025:
        groups["extra"] = [
            Persona(p.id, text) for p, text in zip(tasks, EXTRA, strict=True)
        ]
        if use_goals:
            groups["fresh"] = [
                Persona(p.id, text)
                for p, text in zip(tasks, event_tasks.FRESH, strict=True)
            ]
    return contexts, groups


async def evaluate(
    html: dict[int, Path], models: Path, answers: dict[str, Any], *, use_goals: bool = False,
) -> dict[str, Any]:
    if use_goals:
        event_tasks.validate(answers)
    else:
        check_answers(answers)
    samples: dict[str, Any] = {}
    for spec, model in ((SPEC, MiniLM), (E5_SPEC, E5Small)):
        is_e5 = spec == E5_SPEC
        if use_goals and is_e5:
            continue
        encoder = model(models / ("e5" if is_e5 else "minilm"))
        cache = EmbeddingCache(spec, cache_dir=models)
        for year in (2024, 2025):
            study = sample(html[year].read_text(encoding="utf-8"), year=year)
            path = DATA_DIR / f"highload{year}_features.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            if signature(study) != data["meta"]["signature"]:
                raise ValueError("Состав каталога изменился")
            events = [replace(e, **data["events"][str(e.id)]) for e in study.events]
            docs = await cache.passages(
                [event_text(e) for e in events], encoder.encode, batch_size=4,
            )
            rows = [event_features(e, v) for e, v in zip(events, docs, strict=True)]
            _check_vectors({e.id: v for e, v in zip(events, docs, strict=True)},
                           {e.id for e in events})
            penalties = background(rows) if not is_e5 and not use_goals else {}
            goals = {}
            if use_goals:
                goal_texts = [
                    answers["tasks"][str(year)][str(e.id)] or event_text(e) for e in events
                ]
                vecs = await cache.passages(goal_texts, encoder.encode, batch_size=8)
                goals = {e.id: v for e, v in zip(events, vecs, strict=True)}
                _check_vectors(goals, {e.id for e in events})
            contexts, groups = _scenarios(study, data["profiles"], use_goals)
            for name, queries in groups.items():
                sample_data = samples.setdefault(name, {
                    "source": study.source, "meta": data["meta"],
                    "targets": {q.id: sorted(study.targets[q.id]) for q in queries},
                    "rankings": {},
                })
                tables = sample_data["rankings"]
                methods = ("e5",) if is_e5 else ("base", *PROMPTS)
                for method in (("base",) if use_goals else methods):
                    texts = [q.about for q in queries]
                    if method in PROMPTS:
                        expansions = answers["responses"][method]
                        texts = [t + "\n" + expansions[key(t)]["text"] for t in texts]
                    vectors = await cache.queries(texts, encoder.encode, batch_size=8)
                    by_task = {q.id: v for q, v in zip(queries, vectors, strict=True)}
                    _check_vectors(by_task, {q.id for q in queries})
                    tables[method] = rank_tasks(rows, contexts, by_task)
                    if use_goals:
                        tables["goals"] = rank_tasks(rows, contexts, by_task, goals=goals)
                    elif method == "base":
                        tables["penalty"] = rank_tasks(rows, contexts, by_task, penalties)
        del encoder
    report: dict[str, Any] = {
        "samples": samples,
        "encoders": [SPEC.key] if use_goals else [SPEC.key, E5_SPEC.key],
        "answers": key(json.dumps(answers, sort_keys=True)),
    }
    if use_goals:
        report["event_tasks"] = True
    return {**report, **summarize(report)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    live = steps.add_parser("generate", help="Запросы к GigaChat, расходуют квоту")
    events = steps.add_parser("events", help="Разбор докладов через GigaChat, расходует квоту")
    run = steps.add_parser("compare")
    run.add_argument("--event-tasks", action="store_true")
    verify = steps.add_parser("verify")
    for step in (live, events, run, verify):
        step.add_argument("--answers", type=Path, required=True)
    for step in (run, verify):
        step.add_argument("--report", type=Path, required=True)
    run.add_argument("--models", type=Path, required=True)
    for year in (2024, 2025):
        for step in (run, events):
            step.add_argument(f"--html{year}", type=Path, required=True)
    args = parser.parse_args()
    if args.step == "events":
        asyncio.run(event_tasks.generate({2024: args.html2024, 2025: args.html2025}, args.answers))
        return
    if args.step == "generate":
        asyncio.run(generate(args.answers))
        return
    answers = json.loads(args.answers.read_text(encoding="utf-8"))
    if args.step == "compare":
        report = asyncio.run(evaluate(
            {2024: args.html2024, 2025: args.html2025}, args.models, answers,
            use_goals=args.event_tasks,
        ))
        args.report.write_text(json.dumps(report, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        if report.get("event_tasks"):
            event_tasks.validate(answers)
        else:
            check_answers(answers)
        if report["answers"] != key(json.dumps(answers, sort_keys=True)):
            raise ValueError("Файл ответов изменился")
        if any(report[k] != v for k, v in summarize(report).items()):
            raise ValueError("Пересчёт не совпал с отчётом")
    print(json.dumps(report["review"]))


if __name__ == "__main__":
    main()
