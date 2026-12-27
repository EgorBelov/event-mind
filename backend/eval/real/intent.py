"""Каждую задачу проверяем на всех профилях. Эталон всегда задаёт задача."""
from __future__ import annotations

from typing import Any

from eval.real.data import ExtractedPersona, Persona
from eval.real.stats import bootstrap_ci, mean, ndcg_at_k
from eval.real.systems import user_context
from eventmind.domain.recommender.intent import rank_intent
from eventmind.domain.recommender.scoring import EventFeatures, UserContext

METHODS = ("profile", "joined", "query", "separate")
Matrix = dict[str, dict[str, list[int]]]


def pairs(personas: list[Persona]) -> list[tuple[Persona, Persona]]:
    return [
        (task, profile) for task in personas if task.id.endswith("-task")
        for profile in personas if profile.id.endswith("-direct")
    ]


def rank_pairs(
    cases: list[tuple[Persona, Persona]],
    events: list[EventFeatures],
    extracted: dict[str, ExtractedPersona],
    queries: dict[str, list[float]],
    joined: list[list[float]],
    general: dict[str, list[int]],
) -> Matrix:
    result: Matrix = {method: {} for method in METHODS}
    for (task, profile), both in zip(cases, joined, strict=True):
        key = f"{task.id}/{profile.id}"
        vector = queries[task.id]
        context = user_context(profile, extracted[profile.id], None)
        result["profile"][key] = general[profile.id]
        result["joined"][key] = list(rank_intent(UserContext(), events, both))[:5]
        result["query"][key] = list(rank_intent(UserContext(), events, vector))[:5]
        result["separate"][key] = list(rank_intent(context, events, vector))[:5]
    return result


def summarize_pairs(targets: dict[str, set[int]], rankings: Matrix) -> dict[str, Any]:
    groups = sorted({key.split("-")[0] for key in targets})
    catalog = set().union(*targets.values())
    if len(groups) < 2 or set(rankings) != set(METHODS):
        raise ValueError("Ожидались все методы и несколько секций")
    expected = {f"{a}-task/{b}-direct" for a in groups for b in groups}
    if any(set(table) != expected for table in rankings.values()):
        raise ValueError("Матрица задач и профилей неполна")
    result: dict[str, Any] = {}
    for same in (True, False):
        # Сначала усредняем по профилям внутри одной задачи, затем по задачам.
        rows = [
            [f"{a}-task/{b}-direct" for b in groups if (a == b) == same] for a in groups
        ]
        metrics = {}
        scores = {}
        for name, table in rankings.items():
            short = empty = hits = 0
            values = []
            for row in rows:
                per_task = []
                for key in row:
                    top = table[key]
                    if len(top) > 5 or len(set(top)) != len(top) or not set(top) <= catalog:
                        raise ValueError("Некорректная подборка")
                    relevant = targets[key.split("/")[0]]
                    score = ndcg_at_k(top, dict.fromkeys(relevant, 3), 5)
                    assert score is not None
                    per_task.append(score)
                    hits += len(relevant.intersection(top))
                    short += len(top) < 5
                    empty += not top
                values.append(mean(per_task))
            scores[name] = values
            metrics[name] = {
                "ndcg5": mean(values), "hits": hits, "short": short, "empty": empty,
            }

        contrasts = {}
        for control in ("query", "joined", "profile"):
            diff = [a - b for a, b in zip(scores["separate"], scores[control], strict=True)]
            contrasts[control] = {"delta": mean(diff), "interval": list(bootstrap_ci(diff))}
        result["same" if same else "different"] = {
            "cases": sum(map(len, rows)), "metrics": metrics, "separate_minus": contrasts,
        }
    return result
