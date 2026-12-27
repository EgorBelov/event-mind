"""Сравнение при холодном старте. Все методы получают одни и те же события."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from eval.real.data import CorpusEvent, ExtractedPersona, Persona
from eval.real.encoders import EmbeddingCache
from eval.real.extract import signature
from eval.real.highload import Study, fingerprint
from eval.real.intent import pairs, rank_pairs, summarize_pairs
from eval.real.minilm import REVISION, SPEC, MiniLM
from eval.real.stats import bootstrap_ci, mean, ndcg_at_k, precision_at_k
from eval.real.systems import (
    EmbeddingSystem,
    LexicalSystem,
    QualityPopSystem,
    RandomSystem,
    event_features,
    event_text,
    persona_text,
    user_context,
)
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.domain.recommender.weights import ScoringWeights
from eventmind.domain.search.fusion import reciprocal_rank_fusion

Rankings = dict[str, dict[str, list[int]]]
K = 5
# У докладов нет серии, расчёт свежести нейтрален для всех участников сравнения.
NOW = datetime(2024, 12, 1, tzinfo=UTC)


_Key = TypeVar("_Key", str, int)


def _check_vectors(vectors: dict[_Key, list[float]], keys: set[_Key]) -> None:
    if vectors.keys() != keys or any(
        len(v) != 384 or not all(map(math.isfinite, v)) or not any(v) for v in vectors.values()
    ):
        raise ValueError("Неполные или некорректные векторы")


def rank(
    events: list[CorpusEvent], personas: list[Persona], extracted: dict[str, ExtractedPersona],
    titles: dict[int, list[float]], documents: dict[int, list[float]],
    queries: dict[str, list[float]], profiles: dict[str, list[float]],
) -> Rankings:
    """Секции, эталонные ответы и URL в расчёте места не используются."""
    for event_vectors in (titles, documents):
        _check_vectors(event_vectors, {e.id for e in events})
    for user_vectors in (queries, profiles):
        _check_vectors(user_vectors, {p.id for p in personas})
    if set(extracted) != set(profiles):
        raise ValueError("Неполные профили")
    systems = (
        RandomSystem(events), QualityPopSystem(events),
        LexicalSystem(events, kind="bm25"), LexicalSystem(events, kind="tfidf"),
        EmbeddingSystem("title", events, queries, titles),
        EmbeddingSystem("description", events, queries, documents),
        EmbeddingSystem("profile", events, profiles, documents),
    )
    rankings = {
        s.name: {p.id: s.rank(p, K) for p in personas}
        for s in systems
    }
    # Ничьи разрешаются по номеру доклада, без подсказки от порядка векторного поиска.
    features = [event_features(e, documents[e.id]) for e in sorted(events, key=lambda e: e.id)]
    no_mmr = ScoringWeights(mmr_lambda=1)
    simple = HybridRanker(replace(no_mmr, quality=0, hype=0, freshness=0))
    rankers = {
        "rules": HybridRanker(strategy="rules"),
        "rules_vectors": simple,
        "rules_raw": simple,
        "focused": HybridRanker(strategy="focused"),
        "no_mmr": HybridRanker(no_mmr),
        "hybrid": HybridRanker(),
    }
    for name, engine in rankers.items():
        rankings[name] = {}
        for p in personas:
            embedding = queries[p.id] if name == "rules_raw" else profiles[p.id]
            ctx = user_context(p, extracted[p.id], embedding)
            result = engine.rank(ctx, features, {}, now=NOW, limit=K)
            rankings[name][p.id] = [row.event_id for row in result]
    # Дополнительная гипотеза после первого прогона. Те же пятёрки, равный вес.
    rankings["fusion"] = {}
    for p in personas:
        merged = reciprocal_rank_fusion(
            [rankings["bm25"][p.id], rankings["rules_vectors"][p.id]]
        )
        rankings["fusion"][p.id] = [eid for eid, _ in merged[:K]]
    return rankings


def summarize(targets: dict[str, set[int]], rankings: Rankings) -> dict[str, Any]:
    """Два запроса одной секции образуют одну зависимую пару для бутстрапа."""
    groups = sorted({pid.split("-")[0] for pid in targets})
    paired = [(f"{g}-direct", f"{g}-task") for g in groups]
    expected = {pid for pair in paired for pid in pair}
    if not rankings or not paired or set(targets) != expected or any(
        len(targets[a]) != K or targets[a] != targets[b] for a, b in paired
    ):
        raise ValueError("Ожидались два запроса и пять целевых событий на секцию")
    universe = set().union(*targets.values())
    if len(universe) != len(groups) * K:
        raise ValueError("Секции пересекаются")
    metrics = {}
    scores = {}
    for name, by_query in rankings.items():
        if set(by_query) != expected:
            raise ValueError("Пропущен запрос")
        dcg = {}
        precision = []
        first = []
        for pid, top in by_query.items():
            if len(top) != K or len(set(top)) != K or not set(top) <= universe:
                raise ValueError("Ожидались пять разных событий из каталога")
            labels = {eid: 3 if eid in targets[pid] else 0 for eid in universe}
            value = ndcg_at_k(top, labels, K)
            assert value is not None
            dcg[pid] = value
            precision.append(precision_at_k(top, labels, K))
            first.append(float(top[0] in targets[pid]))
        metrics[name] = {
            "ndcg5": mean(list(dcg.values())), "precision5": mean(precision),
            "hit1": mean(first), "direct": mean([dcg[a] for a, _ in paired]),
            "task": mean([dcg[b] for _, b in paired]),
        }
        scores[name] = [mean([dcg[a], dcg[b]]) for a, b in paired]

    contrasts = {}
    for left, right in (
        ("description", "bm25"), ("description", "title"), ("profile", "description"),
        ("rules_vectors", "rules"), ("no_mmr", "rules_vectors"), ("hybrid", "no_mmr"),
        ("hybrid", "bm25"), ("hybrid", "description"), ("focused", "hybrid"),
        ("rules_vectors", "hybrid"), ("rules_vectors", "bm25"),
        ("fusion", "rules_vectors"), ("rules_raw", "rules_vectors"),
        ("rules_raw", "hybrid"), ("rules_raw", "bm25"),
    ):
        if left in scores and right in scores:
            diff = [a - b for a, b in zip(scores[left], scores[right], strict=True)]
            contrasts[f"{left}-{right}"] = {
                "delta": mean(diff), "interval": list(bootstrap_ci(diff, seed=42)),
                "wins": sum(d > 1e-10 for d in diff), "losses": sum(d < -1e-10 for d in diff),
            }
    return {"metrics": metrics, "contrasts": contrasts}


async def compare(study: Study, features: Path, model: Path, output: Path) -> None:
    data = json.loads(features.read_text(encoding="utf-8"))
    if data["meta"]["signature"] != signature(study):
        raise ValueError("Описание или запрос изменились. Сверьте версию снимка.")
    events = [replace(e, **data["events"][str(e.id)]) for e in study.events]
    people = study.personas
    extracted = {k: ExtractedPersona(id=k, **v) for k, v in data["profiles"].items()}
    cache = EmbeddingCache(SPEC, cache_dir=model.parent)
    encoder = MiniLM(model)
    ids = [e.id for e in events]
    pids = [p.id for p in people]
    titles = await cache.passages([e.title for e in events], encoder.encode, batch_size=8)
    docs = await cache.passages([event_text(e) for e in events], encoder.encode, batch_size=8)
    queries = await cache.queries([p.about for p in people], encoder.encode, batch_size=8)
    profiles = await cache.queries(
        [persona_text(p, extracted[p.id]) for p in people], encoder.encode, batch_size=8
    )
    rankings = rank(
        events, people, extracted, dict(zip(ids, titles, strict=True)),
        dict(zip(ids, docs, strict=True)), dict(zip(pids, queries, strict=True)),
        dict(zip(pids, profiles, strict=True)),
    )
    result = {
        "source": study.source, "encoder": SPEC.model, "revision": REVISION,
        "meta": data["meta"], "fingerprints": {e.id: fingerprint(e) for e in events},
        "targets": {k: sorted(v) for k, v in study.targets.items()},
        "rankings": rankings, **summarize(study.targets, rankings),
    }
    if study.year == 2025:
        cases = pairs(people)
        joined = await cache.queries(
            [f"{profile.about} {task.about}" for task, profile in cases],
            encoder.encode, batch_size=8,
        )
        _check_vectors(dict(enumerate(joined)), set(range(len(cases))))
        event_rows = [event_features(e, vec) for e, vec in zip(events, docs, strict=True)]
        table = rank_pairs(
            cases, event_rows, extracted, dict(zip(pids, queries, strict=True)),
            joined, rankings["hybrid"],
        )
        result["pairs"] = table
        result["intent"] = summarize_pairs(study.targets, table)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
