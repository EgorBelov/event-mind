"""HybridRanker — взвешенная сумма компонентов + MMR + series anti-flood.

Каждый компонент в try/except (сбой одного не рушит выдачу — деградация).
Веса и математика — из `domain/recommender`. Активны rule/cosine/bayesian/
skill_gap/quality/hype/freshness; bandit/gnn — заделы (веса есть, скореров нет).
"""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

import structlog

from eventmind.domain.recommender.bayesian import (
    PRIOR_ALPHA,
    PRIOR_BETA,
    posterior_mean,
    thompson_score,
)
from eventmind.domain.recommender.mmr import RankedItem, mmr_rerank, series_anti_flood
from eventmind.domain.recommender.scoring import (
    EventFeatures,
    RankingStrategy,
    UserContext,
    cosine_similarity,
    freshness_score,
    interest_score,
    preference_score,
    rule_score,
    skill_gap_score,
)
from eventmind.domain.recommender.weights import ScoringWeights

_logger = structlog.get_logger("eventmind.recommender")

BayesianStats = dict[str, tuple[float, float]]


def _active_stats(stats: BayesianStats) -> BayesianStats:
    """После отмены сохранения строки могут остаться без единого наблюдения."""
    return stats if any(pair != (PRIOR_ALPHA, PRIOR_BETA) for pair in stats.values()) else {}


@dataclass(slots=True)
class ScoredEvent:
    event_id: int
    score: float
    breakdown: dict[str, float] = field(default_factory=dict)
    order_reasons: list[str] = field(default_factory=list)


class HybridRanker:
    def __init__(
        self, weights: ScoringWeights | None = None, *, strategy: RankingStrategy = "hybrid"
    ) -> None:
        self.strategy = strategy
        self._w = weights or ScoringWeights()

    def _breakdown(
        self,
        user: UserContext,
        event: EventFeatures,
        stats: BayesianStats,
        *,
        now: datetime,
        rng: random.Random | None,
    ) -> dict[str, float]:
        """Вклады компонент. `rng=None` — детерминированно (для объяснения):
        Bayesian — среднее апостериорного Beta вместо сэмпла Thompson."""
        w = self._w
        out: dict[str, float] = {}

        def safe(name: str, fn: Callable[[], float]) -> None:
            try:
                out[name] = float(fn())
            except Exception as exc:
                _logger.warning("scorer_failed", scorer=name, event_id=event.id, error=str(exc))
                out[name] = 0.0

        if self.strategy == "rules":
            safe("rule", lambda: rule_score(user, event))
            return out
        if self.strategy == "focused":
            # Контроль с равными весами. Пропущенный сигнал не даёт бонуса.
            safe("interest", lambda: interest_score(user, event) / 4)
            safe("skill_gap", lambda: skill_gap_score(user, event) / 4)
            safe("cosine", lambda: max(0.0, min(1.0, cosine_similarity(
                user.embedding, event.embedding
            ))) / 4)
            safe("preferences", lambda: preference_score(user, event) / 4)
            return out

        safe("rule", lambda: rule_score(user, event) * w.rule)
        if event.semantic is None:
            safe("cosine", lambda: cosine_similarity(user.embedding, event.embedding) * w.cosine)
        else:
            out["semantic"] = event.semantic * w.cosine
        # Cold-start: у пользователя нет ни одной topic-статы → Thompson сэмплил бы
        # Beta(1,1) (равномерный шум) на каждое событие и с весом bayesian заглушал
        # бы сигнал quality/freshness, делая выдачу случайной. Пока статов нет —
        # bayesian=0 (ранжируем по контенту/качеству/свежести); exploration
        # включается, как только появляется первый фидбэк.
        def bayesian() -> float:
            if not stats:
                return 0.0
            if rng is None:
                return posterior_mean(stats, event.topics)
            return thompson_score(stats, event.topics, rng=rng)

        safe("bayesian", lambda: bayesian() * w.bayesian)
        safe("skill_gap", lambda: skill_gap_score(user, event) * w.skill_gap)
        safe("quality", lambda: (event.quality_score or 0) * w.quality)
        safe("hype", lambda: (event.hype_score or 0) * w.hype)
        safe(
            "freshness",
            lambda: freshness_score(
                event.start_at, now=now, half_life_days=w.freshness_half_life_days
            )
            * w.freshness,
        )
        if event.semantic is not None:
            for name in out:
                if name != "semantic":
                    out[name] *= 0.1
        return out

    def explain(
        self, user: UserContext, event: EventFeatures, stats: BayesianStats, *, now: datetime
    ) -> dict[str, float]:
        """Детерминированный разбор балла события по компонентам (P1 №11)."""
        return self._breakdown(user, event, _active_stats(stats), now=now, rng=None)

    def rank(
        self,
        user: UserContext,
        events: list[EventFeatures],
        stats: BayesianStats,
        *,
        now: datetime,
        limit: int = 20,
        rng: random.Random | None = None,
    ) -> list[ScoredEvent]:
        if self.strategy == "hybrid":
            stats = _active_stats(stats)
            rng = rng or random.Random()
        scored: list[ScoredEvent] = []
        by_features: dict[int, EventFeatures] = {}
        for ev in events:
            if self.strategy == "hybrid" and ev.semantic is not None and ev.semantic < 0.30:
                continue
            breakdown = self._breakdown(user, ev, stats, now=now, rng=rng)
            scored.append(
                ScoredEvent(event_id=ev.id, score=sum(breakdown.values()), breakdown=breakdown)
            )
            by_features[ev.id] = ev

        series_counts = Counter(ev.series_slug for ev in events if ev.series_slug)
        if self.strategy != "hybrid":
            def sort_key(item: ScoredEvent) -> tuple[float, bool, datetime, int]:
                start = by_features[item.event_id].start_at
                return -item.score, start is None, start or now, item.event_id

            scored.sort(key=sort_key)
            seen: set[str] = set()
            result = []
            for item in scored:
                series = by_features[item.event_id].series_slug
                if series:
                    if series in seen:
                        continue
                    seen.add(series)
                    if series_counts[series] > 1:
                        item.order_reasons.append("Из нескольких похожих встреч выбрали одну")
                result.append(item)
            return result[:limit]

        scored.sort(key=lambda s: s.score, reverse=True)

        # MMR-диверсификация головы + анти-флуд серий.
        ranked_items = [
            RankedItem(
                event_id=s.event_id,
                score=s.score,
                embedding=by_features[s.event_id].embedding,
                series_slug=by_features[s.event_id].series_slug,
                start_at=by_features[s.event_id].start_at,
            )
            for s in scored
        ]
        score_by_id = {s.event_id: s for s in scored}
        before = {s.event_id: i for i, s in enumerate(scored, 1)}
        ranked_items = mmr_rerank(ranked_items, lambda_=self._w.mmr_lambda)
        for position, row in enumerate(ranked_items, 1):
            old = before[row.event_id]
            if old != position:
                score_by_id[row.event_id].order_reasons.append(
                    "Порядок встреч изменён, чтобы чередовать разные темы"
                )
        before = {row.event_id: i for i, row in enumerate(ranked_items, 1)}
        ranked_items = series_anti_flood(ranked_items, now=now)

        for position, row in enumerate(ranked_items[:limit], 1):
            reasons = score_by_id[row.event_id].order_reasons
            if row.series_slug and series_counts[row.series_slug] > 1:
                reasons.append("Из этой серии показываем одну встречу с учётом даты")
            old = before[row.event_id]
            if position != old:
                reasons.append("Встреча поднялась выше, когда мы убрали повторы")
        return [score_by_id[it.event_id] for it in ranked_items[:limit]]
