"""Разовый план из уже разобранных описаний. Модель при открытии плана не вызывается."""
from dataclasses import dataclass, field
from math import ceil

from eventmind.application.ports.recommender import (
    CandidateGenerator,
    RecommendationUnitOfWorkFactory,
    UserPrefs,
)
from eventmind.application.ports.security import Clock
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import build_user_context, event_to_features
from eventmind.domain.events.availability import WeekAvailability
from eventmind.domain.events.entities import Event, event_level
from eventmind.domain.events.labels import skill_code, skill_name
from eventmind.domain.recommender.week import WeekOption, choose_week
from eventmind.domain.recommender.weights import ScoringWeights


@dataclass(slots=True)
class WeekStep:
    event: Event
    reason: str


@dataclass(slots=True)
class WeekPreview:
    detail: str
    steps: list[WeekStep] = field(default_factory=list)


class PreviewWeek:
    def __init__(
        self, uow: RecommendationUnitOfWorkFactory, candidates: CandidateGenerator,
        ranker: HybridRanker, clock: Clock, config: RecommenderConfig, weights: ScoringWeights,
    ) -> None:
        self._uow = uow
        self._candidates = candidates
        self._ranker = ranker
        self._clock = clock
        self._config = config
        self._weights = weights

    async def execute(
        self, user_id: int, availability: WeekAvailability, *, skills: list[str],
        budget_minutes: int, break_minutes: int,
    ) -> WeekPreview:
        now = self._clock.now()
        if all(w.end <= now for w in availability.windows):
            return WeekPreview("Это время уже прошло. Выберите другие даты.")
        async with self._uow() as uow:
            prefs = await uow.get_user_prefs(user_id) or UserPrefs()
            stats = await uow.load_bayesian_stats(
                user_id, now=now, gamma=self._weights.bayes_decay_per_day
            )
            profile = await uow.get_profile(user_id) if not skills else None

        # Сохранённые предположения о навыках могут устареть после смены цели.
        wanted = {skill_code(s) for s in skills}
        if profile and profile.goals:
            wanted = {skill_code(s) for s in profile.skill_gaps}
            wanted.difference_update(skill_code(s) for s in profile.stack)
        blocked = {skill_code(s) for s in prefs.anti_interests}
        wanted -= blocked | {"", "any", "unknown"}
        if not wanted:
            return WeekPreview(
                "Укажите темы, которые хотите изучить на этой неделе. "
                "Проверьте, что они не входят в список нежелательных тем."
            )
        context = build_user_context(prefs, stats)
        context.skill_gaps = wanted

        async def collect(skills: set[str]) -> list[Event]:
            return await self._candidates.generate(
                user_embedding=prefs.embedding, city=prefs.city, topic_codes=tuple(sorted(skills)),
                limit=self._config.candidate_limit, now=now, exclude_interacted_by=user_id,
                availability=availability, excluded_topics=tuple(prefs.anti_interests),
                max_minutes=budget_minutes,
            )

        options: list[WeekOption] = []
        by_id: dict[int, Event] = {}

        def select(events: list[Event]) -> tuple[WeekOption, ...]:
            for event in events:
                if (event.id is None or event.id in by_id or not event.start_at
                        or not event.end_at or event.date_only):
                    continue
                tags = {skill_code(s) for s in [*event.topics, *event.tech_stack]}
                matches = wanted & tags
                if not matches or blocked & tags:
                    continue
                parts = self._ranker.explain(context, event_to_features(event), stats, now=now)
                options.append(WeekOption(
                    event.id, event.start_at, event.end_at, frozenset(matches), sum(parts.values()),
                    event_level(event),
                ))
                by_id[event.id] = event
            return choose_week(
                options, availability, now=now, budget_minutes=budget_minutes,
                break_minutes=break_minutes,
            )

        events = await collect(wanted)
        plan = select(events)
        # Даже если в пуле есть все темы, встречи могут быть несовместимы.
        # Один повтор по незакрытым целям с сохранением исходных вариантов.
        if events and len(events) == self._config.candidate_limit:
            missing = wanted.difference(*(item.skills for item in plan))
            if missing and missing != wanted:
                plan = select(await collect(missing))
        if not plan:
            return WeekPreview(
                "На это время не нашлось встреч по выбранным темам с точным расписанием. "
                "Измените время или посмотрите общую ленту."
            )
        minutes = ceil(sum((item.end - item.start).total_seconds() for item in plan) / 60)
        preview = WeekPreview(f"На занятия уйдёт {minutes} мин. из {budget_minutes} мин.")
        for item in plan:
            names = [name for s in sorted(item.skills) if (name := skill_name(s))]
            subject = ", ".join(names)
            reason = "В описании есть одна из тем вашего плана."
            if len(names) == 1:
                reason = f"Встреча по вашей теме — {subject}."
            elif names:
                reason = f"Встреча по вашим темам — {subject}."
            preview.steps.append(WeekStep(by_id[item.event_id], reason))
        return preview
