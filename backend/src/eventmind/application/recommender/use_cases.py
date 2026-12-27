"""Use-case'ы рекомендера: read-only выдача (с кэшем) и online-обучение по feedback."""
from __future__ import annotations

import json
import secrets
from dataclasses import asdict, dataclass, field

from eventmind.application.ports.cache import Cache
from eventmind.application.ports.recommender import (
    BayesianStats,
    CandidateGenerator,
    RecommendationUnitOfWorkFactory,
    UserPrefs,
)
from eventmind.application.ports.security import Clock
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.snapshots import Decision, read_feed, save_decisions
from eventmind.domain.events.availability import Availability
from eventmind.domain.events.entities import Event
from eventmind.domain.events.schedule import visible_until
from eventmind.domain.recommender.explain import explain_match
from eventmind.domain.recommender.feedback import HideReason, check_feedback
from eventmind.domain.recommender.replacement import replacement_reason
from eventmind.domain.recommender.scoring import EventFeatures, UserContext
from eventmind.domain.recommender.user_model import merge_declared_topics
from eventmind.domain.recommender.weights import ScoringWeights


def recommendation_cache_key(user_id: int) -> str:
    """Ключ кэша персональной выдачи — сбрасывать при любом изменении модели
    пользователя (оценки, профиль, город/формат)."""
    return f"reco:v2:{user_id}"


_cache_key = recommendation_cache_key


@dataclass(slots=True)
class RecommendationItem:
    event_id: int
    title: str
    description: str
    date: str
    city: str
    format: str
    event_type: str | None
    source_url: str | None
    score: float
    feed_id: str = ""
    reasons: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    start_at: str | None = None
    end_at: str | None = None
    time_precision: str = "unknown"
    utc_offset_minutes: int | None = None


def build_user_context(prefs: UserPrefs, stats: BayesianStats) -> UserContext:
    """Собрать профиль скоринга: выученные интересы (темы с α>β) + объявленные в
    текстовом профиле; анти-интересы — штраф в rule-скоринге."""
    learned = {code: int(round(a - b)) for code, (a, b) in stats.items() if a > b}
    weights = merge_declared_topics(learned, prefs.interests, prefs.anti_interests)
    topics = (set(learned) | set(prefs.interests)) - set(prefs.anti_interests)
    return UserContext(
        topics=topics,
        topic_weights=weights,
        preferred_format=prefs.preferred_format,
        city=prefs.city,
        embedding=prefs.embedding,
        skill_gaps=set(prefs.skill_gaps) - set(prefs.anti_interests),
    )


def event_to_features(event: Event) -> EventFeatures:
    assert event.id is not None
    return EventFeatures(
        id=event.id,
        topics=event.topics,
        format=event.format,
        city=event.city,
        quality_score=event.quality_score,
        hype_score=event.hype_score,
        start_at=event.start_at,
        embedding=event.embedding,
        series_slug=event.series_slug,
        tech_stack=event.tech_stack,
    )


def _to_item(event: Event, score: float, feed_id: str, reasons: list[str]) -> RecommendationItem:
    assert event.id is not None
    return RecommendationItem(
        event_id=event.id,
        title=event.title,
        description=event.description,
        date=event.date,
        start_at=event.public_start,
        end_at=event.end_at.isoformat() if event.end_at else None,
        time_precision=event.time_precision,
        utc_offset_minutes=event.utc_offset_minutes,
        city=event.city,
        format=event.format,
        event_type=event.event_type,
        source_url=event.source_url,
        score=round(score, 4),
        feed_id=feed_id,
        reasons=reasons,
        topics=event.topics,
    )


@dataclass(slots=True)
class Replacement:
    detail: str
    item: RecommendationItem | None = None


class GetRecommendations:
    """Read-only выдача рекомендаций (hot-path через кэш)."""

    def __init__(
        self,
        uow_factory: RecommendationUnitOfWorkFactory,
        candidate_generator: CandidateGenerator,
        ranker: HybridRanker,
        cache: Cache,
        clock: Clock,
        config: RecommenderConfig,
        weights: ScoringWeights,
    ) -> None:
        self._uow_factory = uow_factory
        self._candidates = candidate_generator
        self._ranker = ranker
        self._cache = cache
        self._clock = clock
        self._config = config
        self._weights = weights
        # Один ключ на аккаунт сохраняет единый сброс по всем каналам.
        self._policy = {
            "retrieval": "mixed-v2",
            "decisions": 3,
            "strategy": ranker.strategy,
            "weights": asdict(weights),
            "candidates": config.candidate_limit,
            "limit": config.result_limit,
        }

    async def execute(
        self, user_id: int, *, availability: Availability | None = None
    ) -> list[RecommendationItem]:
        now = self._clock.now()
        if availability is not None and availability.end <= now:
            raise ValueError("Это время уже прошло. Выберите другой период.")
        # Разовый запрос не читает и не перезаписывает кэш обычной ленты.
        cached = None if availability else await self._cache.get(_cache_key(user_id))
        if cached is not None:
            payload = json.loads(cached)
            expires = payload.get("expires")
            if payload["policy"] == self._policy and (expires is None or now.timestamp() < expires):
                return [RecommendationItem(**row) for row in payload["items"]]

        async with self._uow_factory() as uow:
            prefs = await uow.get_user_prefs(user_id) or UserPrefs()
            stats = await uow.load_bayesian_stats(
                user_id, now=now, gamma=self._weights.bayes_decay_per_day
            )

        context = build_user_context(prefs, stats)
        candidates = await self._candidates.generate(
            topic_codes=tuple(sorted(context.topics | context.skill_gaps)),
            user_embedding=prefs.embedding,
            city=prefs.city,
            limit=self._config.candidate_limit,
            now=now,
            exclude_interacted_by=user_id,
            availability=availability,
        )
        by_id = {ev.id: ev for ev in candidates if ev.id is not None}
        features = {e.id: event_to_features(e) for e in by_id.values()}
        ranked = self._ranker.rank(
            context,
            list(features.values()),
            stats,
            now=now,
            limit=self._config.result_limit,
        )
        feed_id = secrets.token_hex(12)
        items = []
        decisions = {}
        for scored in ranked:
            eid = scored.event_id
            reasons = explain_match(
                context, features[eid], now=now, strategy=self._ranker.strategy,
                breakdown=scored.breakdown,
            )
            if availability:
                reasons.insert(0, "Встреча полностью укладывается в выбранное время")
            decisions[eid] = Decision(reasons, scored.breakdown, scored.order_reasons)
            items.append(_to_item(by_id[eid], scored.score, feed_id, reasons))
        await save_decisions(
            self._cache, user_id, feed_id, decisions, ttl=self._config.cache_ttl_seconds,
            availability=availability,
        )

        if availability:
            return items

        expirations = (
            visible_until(e.start_at, e.end_at, e.date_only)
            for e in (by_id[item.event_id] for item in items)
        )
        expires = min((d.timestamp() for d in expirations if d is not None), default=None)
        await self._cache.set(
            _cache_key(user_id),
            json.dumps(
                {"policy": self._policy, "expires": expires, "items": [asdict(it) for it in items]},
                ensure_ascii=False,
            ),
            ttl_seconds=self._config.cache_ttl_seconds,
        )
        return items

    async def replacement(self, user_id: int, event_id: int, feed_id: str) -> Replacement:
        snapshot = await read_feed(self._cache, user_id, feed_id, event_id)
        if snapshot is None:
            return Replacement("Эта подборка уже недоступна. Обновите ленту.")
        shown, window = snapshot
        now = self._clock.now()
        async with self._uow_factory() as uow:
            hidden = await uow.hidden_event(user_id, event_id)
            if hidden is None:
                return Replacement("Для замены нужно скрыть встречу и указать причину.")
            original, reason = hidden
            prefs = await uow.get_user_prefs(user_id) or UserPrefs()
            stats = await uow.load_bayesian_stats(
                user_id, now=now, gamma=self._weights.bayes_decay_per_day
            )
        context = build_user_context(prefs, stats)
        topics = set(original.topics)
        if reason == "topic":
            topics = (context.topics | context.skill_gaps) - topics
        candidates = await self._candidates.generate(
            topic_codes=tuple(sorted(topics)), user_embedding=prefs.embedding, city=prefs.city,
            limit=self._config.candidate_limit, now=now, exclude_interacted_by=user_id,
            availability=window,
        )
        excluded = set(prefs.anti_interests)
        options: list[tuple[Event, str, dict[str, float]]] = []
        for event in candidates:
            if event.id is None or excluded.intersection(event.topics):
                continue
            why = replacement_reason(original, event, reason, now=now)
            if why is None:
                continue
            features = event_to_features(event)
            parts = self._ranker.explain(context, features, stats, now=now)
            options.append((event, why, parts))
        if not options:
            if window:
                return Replacement("На выбранное время подходящей замены пока нет.")
            return Replacement("Пока не нашли подходящую замену.")
        # Выбираем одну встречу без случайной перестановки. При равенстве решает её номер.
        picked, explanation, breakdown = max(
            options, key=lambda x: (x[0].id not in shown, sum(x[2].values()), -(x[0].id or 0))
        )
        assert picked.id is not None
        reasons = [explanation]
        if window:
            reasons.append("Встреча полностью укладывается в выбранное время")
        reasons.extend(explain_match(
            context, event_to_features(picked), now=now, strategy=self._ranker.strategy,
            breakdown=breakdown,
        ))
        version = secrets.token_hex(12)
        await save_decisions(
            self._cache, user_id, version, {picked.id: Decision(reasons, breakdown, [])},
            ttl=self._config.cache_ttl_seconds, availability=window,
        )
        detail = "Эта встреча уже есть в подборке." if picked.id in shown else "Ещё один вариант"
        return Replacement(detail, _to_item(picked, sum(breakdown.values()), version, reasons))


class RecordInteraction:
    """Записать feedback + онлайн-обновить Bayesian-статы + прогреть эмбеддинг + сброс кэша."""

    def __init__(
        self,
        uow_factory: RecommendationUnitOfWorkFactory,
        cache: Cache,
        clock: Clock,
        weights: ScoringWeights,
    ) -> None:
        self._uow_factory = uow_factory
        self._cache = cache
        self._clock = clock
        self._weights = weights

    async def execute(
        self, user_id: int, event_id: int, action: str, *,
        reason: HideReason | None = None, scope: str | None = None,
    ) -> None:
        check_feedback(action, reason, scope)
        async with self._uow_factory() as uow:
            if action == "unhide":
                await uow.remove_interactions(user_id, event_id, "hide")
            elif action == "hide":
                await uow.record_interaction(user_id, event_id, action, reason=reason)
            else:
                await uow.record_interaction(user_id, event_id, action)
            if action in ("like", "dislike", "save"):
                codes = await uow.get_event_topic_codes(event_id)
                await uow.apply_feedback_to_stats(
                    user_id,
                    codes,
                    action,
                    1,
                    now=self._clock.now(),
                    gamma=self._weights.bayes_decay_per_day,
                )
                await uow.recompute_user_embedding(user_id)
            await uow.commit()
        await self._cache.delete(_cache_key(user_id))


class RefreshUserEmbeddings:
    """Пересчитать эмбеддинги пользователей после backfill событий.

    Эмбеддинг пользователя — среднее векторов понравившихся событий; если вектор
    события появился позже лайка (backfill), профиль пользователя устарел или
    пуст. Пересчитываем тех, кто лайкал/сохранял досчитанные события, и
    сбрасываем им кэш выдачи.
    """

    def __init__(self, uow_factory: RecommendationUnitOfWorkFactory, cache: Cache) -> None:
        self._uow_factory = uow_factory
        self._cache = cache

    async def execute(self, event_ids: list[int], *, limit: int = 1000) -> int:
        if not event_ids:
            return 0
        async with self._uow_factory() as uow:
            user_ids = await uow.users_with_positive_feedback_on(event_ids, limit=limit)
            for user_id in user_ids:
                await uow.recompute_user_embedding(user_id)
            await uow.commit()
        for user_id in user_ids:
            await self._cache.delete(_cache_key(user_id))
        return len(user_ids)


@dataclass(slots=True)
class SavedPage:
    items: list[Event]
    total: int
    offset: int


class ListSavedEvents:
    """«Сохранённое» пользователя — общее для веба и бота (последние — первыми)."""

    def __init__(self, uow_factory: RecommendationUnitOfWorkFactory) -> None:
        self._uow_factory = uow_factory

    async def execute(self, user_id: int, *, offset: int = 0, limit: int = 10) -> SavedPage:
        async with self._uow_factory() as uow:
            items, total = await uow.list_saved(user_id, offset=offset, limit=limit)
        return SavedPage(items=items, total=total, offset=offset)


class RemoveSavedEvent:
    """Убрать событие из сохранённого: удалить save, откатить Bayesian-сигнал
    (direction=-1), пересчитать эмбеддинг пользователя, сбросить кэш выдачи."""

    def __init__(
        self,
        uow_factory: RecommendationUnitOfWorkFactory,
        cache: Cache,
        clock: Clock,
        weights: ScoringWeights,
    ) -> None:
        self._uow_factory = uow_factory
        self._cache = cache
        self._clock = clock
        self._weights = weights

    async def execute(self, user_id: int, event_id: int) -> bool:
        async with self._uow_factory() as uow:
            removed = await uow.remove_interactions(user_id, event_id, "save")
            if not removed:
                return False
            codes = await uow.get_event_topic_codes(event_id)
            await uow.apply_feedback_to_stats(
                user_id,
                codes,
                "save",
                -1,
                now=self._clock.now(),
                gamma=self._weights.bayes_decay_per_day,
            )
            await uow.recompute_user_embedding(user_id)
            await uow.commit()
        await self._cache.delete(_cache_key(user_id))
        return True
