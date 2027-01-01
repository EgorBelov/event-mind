"""Use-case'ы рекомендера: read-only выдача (с кэшем) и online-обучение по feedback."""
from __future__ import annotations

import json
import math
import secrets
from dataclasses import asdict, dataclass, field

from eventmind.application.ports.cache import Cache
from eventmind.application.ports.embedding import QueryEmbeddingProvider
from eventmind.application.ports.recommender import (
    BayesianStats,
    CandidateGenerator,
    RecommendationUnitOfWorkFactory,
    UserPrefs,
)
from eventmind.application.ports.security import Clock
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.meaning import relevance
from eventmind.application.recommender.ranker import HybridRanker, ScoredEvent
from eventmind.application.recommender.snapshots import Decision, read_feed, save_decisions
from eventmind.application.recommender.utility import QueryUtility
from eventmind.domain.events.availability import Availability
from eventmind.domain.events.entities import Event
from eventmind.domain.events.schedule import visible_until
from eventmind.domain.recommender.explain import explain_match
from eventmind.domain.recommender.feedback import HideReason, check_feedback
from eventmind.domain.recommender.intent import intent_components, rank_intent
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


def build_user_context(
    prefs: UserPrefs, stats: BayesianStats, *, new_topic: bool = False,
) -> UserContext:
    """Собрать профиль скоринга: выученные интересы (темы с α>β) + объявленные в
    текстовом профиле; анти-интересы — штраф в rule-скоринге."""
    if new_topic:
        return UserContext(topic_weights=merge_declared_topics({}, [], prefs.anti_interests))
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


class IntentUnavailable(Exception):
    """Не удалось обработать задачу. Обычная лента остаётся доступной."""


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
        *,
        encoder: QueryEmbeddingProvider | None = None,
        utility: QueryUtility | None = None,
    ) -> None:
        self._utility = utility
        self._encoder = encoder
        self._uow_factory = uow_factory
        self._candidates = candidate_generator
        self._ranker = ranker
        self._cache = cache
        self._clock = clock
        self._config = config
        self._weights = weights
        # Один ключ на аккаунт сохраняет единый сброс по всем каналам.
        self._policy = {
            "semantic": config.encoder_version if config.semantic_profile else None,
            "retrieval": "mixed-v4",
            "decisions": 3,
            "strategy": ranker.strategy,
            "weights": asdict(weights),
            "candidates": config.candidate_limit,
            "limit": config.result_limit,
        }

    async def _encode(self, intent: str) -> list[float]:
        if not intent.strip() or len(intent) > 500:
            raise ValueError("Опишите задачу в пределах 500 знаков.")
        if self._encoder is None:
            raise IntentUnavailable
        try:
            vector = await self._encoder.embed_once(intent.strip())
        except Exception:
            raise IntentUnavailable from None
        if (len(vector) != self._encoder.dimension or not all(map(math.isfinite, vector))
                or not any(vector)):
            raise IntentUnavailable
        return vector

    async def execute(
        self, user_id: int, *, availability: Availability | None = None,
        intent: str | None = None, new_topic: bool = False,
    ) -> list[RecommendationItem]:
        now = self._clock.now()
        if availability is not None and availability.end <= now:
            raise ValueError("Это время уже прошло. Выберите другой период.")
        # Разовый запрос не читает и не перезаписывает кэш обычной ленты.
        if new_topic and intent is None:
            raise ValueError("Укажите новую тему.")
        query = await self._encode(intent) if intent is not None else None
        cached = None if availability or query else await self._cache.get(_cache_key(user_id))
        if cached is not None:
            payload = json.loads(cached)
            expires = payload.get("expires")
            if payload["policy"] == self._policy and (expires is None or now.timestamp() < expires):
                return [RecommendationItem(**row) for row in payload["items"]]

        async with self._uow_factory() as uow:
            prefs = await uow.get_user_prefs(user_id) or UserPrefs()
            stats = {} if new_topic else await uow.load_bayesian_stats(
                user_id, now=now, gamma=self._weights.bayes_decay_per_day
            )

        context = build_user_context(prefs, stats, new_topic=new_topic)
        candidates = await self._candidates.generate(
            # Не резервируем места по старым интересам за счёт разового запроса.
            topic_codes=() if query else tuple(sorted(context.topics | context.skill_gaps)),
            excluded_topics=tuple(prefs.anti_interests), require_embedding=query is not None,
            user_embedding=query or prefs.embedding,
            city=prefs.city,
            limit=self._config.candidate_limit,
            now=now,
            exclude_interacted_by=user_id,
            availability=availability,
        )
        by_id = {ev.id: ev for ev in candidates if ev.id is not None}
        features = {e.id: event_to_features(e) for e in by_id.values()}
        similarities = None
        if query:
            matches = rank_intent(context, list(features.values()), query)
            if self._utility is not None and intent:
                reviewed = await self._utility.evaluate("task", list(by_id.values())[:20], intent)
                if reviewed is not None:
                    # No old topic bonuses, including when a replacement is requested.
                    new_topic = True
                    seen: set[str] = set()
                    matches = {}
                    for eid, value in reviewed.items():
                        series = by_id[eid].series_slug
                        if series and series in seen:
                            continue
                        if series:
                            seen.add(series)
                        matches[eid] = {"intent": value}
            similarities = {eid: parts["intent"] for eid, parts in matches.items()}
            ranked = [
                ScoredEvent(eid, sum(parts.values()), parts)
                for eid, parts in list(matches.items())[:self._config.result_limit]
            ]
        else:
            pool = list(features.values())
            if (self._config.semantic_profile and self._ranker.strategy == "hybrid"
                    and context.embedding and any(context.embedding)):
                for feature in pool:
                    feature.semantic = relevance(
                        context.embedding, by_id[feature.id], self._config.encoder_version
                    )
            ranked = self._ranker.rank(
                context, pool, stats, now=now, limit=self._config.result_limit,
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
            availability=availability, similarities=similarities, new_topic=new_topic,
        )

        if availability or query:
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
        shown, window = snapshot.shown, snapshot.window
        similarities, new_topic = snapshot.similarities, snapshot.new_topic
        now = self._clock.now()
        async with self._uow_factory() as uow:
            hidden = await uow.hidden_event(user_id, event_id)
            if hidden is None:
                return Replacement("Для замены нужно скрыть встречу и указать причину.")
            original, reason = hidden
            prefs = await uow.get_user_prefs(user_id) or UserPrefs()
            stats = {} if new_topic else await uow.load_bayesian_stats(
                user_id, now=now, gamma=self._weights.bayes_decay_per_day
            )
        context = build_user_context(prefs, stats, new_topic=new_topic)
        topics = set(original.topics)
        if reason == "topic":
            topics = (context.topics | context.skill_gaps) - topics
        candidates = await self._candidates.generate(
            only_ids=tuple(similarities) if similarities is not None else None,
            excluded_topics=tuple(prefs.anti_interests), require_embedding=similarities is not None,
            topic_codes=tuple(sorted(topics)) if similarities is None else (),
            user_embedding=prefs.embedding if similarities is None else None, city=prefs.city,
            limit=self._config.candidate_limit, now=now, exclude_interacted_by=user_id,
            availability=window, replacement_for=(original, reason),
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
            if similarities is not None:
                # Только исходные совпадения. Заново проверяем ограничения и профиль.
                parts = intent_components(context, features, similarities.get(event.id, 0.0))
                if parts is None:
                    continue
            else:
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
            similarities=similarities, new_topic=new_topic,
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
            created = False
            if action == "unhide":
                await uow.remove_interactions(user_id, event_id, "hide")
            elif action == "hide":
                await uow.record_interaction(user_id, event_id, action, reason=reason)
            else:
                created = await uow.record_interaction(user_id, event_id, action)
            if created and action in ("like", "dislike", "save"):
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
