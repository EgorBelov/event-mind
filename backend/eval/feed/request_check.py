"""Поиск и разовая задача на одних входах, без сетевых вызовов."""
import argparse
import asyncio
import json
from copy import deepcopy
from datetime import timedelta
from hashlib import sha256
from statistics import mean
from time import perf_counter
from typing import Any, cast

from eval.agent.world import USER_ID, FixedClock, World
from eval.feed.collect import ROOT, Meter, inputs, profiles
from eval.feed.compare import NOW, Local, catalog, metrics
from eval.feed.request_labels import ANSWERS, DATA, PHRASES, QUERIES
from eventmind.application.ports.llm import LLMGateway
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import GetRecommendations, recommendation_cache_key
from eventmind.application.search.schemas import SearchFilters
from eventmind.application.search.use_cases import NlSearch
from eventmind.domain.events.entities import Event
from eventmind.domain.events.labels import skill_code
from eventmind.domain.recommender.user_model import profile_embedding_text
from eventmind.domain.recommender.weights import ScoringWeights

Row = dict[str, Any]


class Encoder(Local):
    async def embed_once(self, text: str) -> list[float]:
        return await self.embed_text(text)


class Replay:
    def __init__(self, answer: Row):
        self.answer = answer

    async def structured_output(self, *args: Any, **kwargs: Any) -> SearchFilters:
        return SearchFilters.model_validate(self.answer)


def grade(ids: list[int], labels: list[int], forbidden: set[int]) -> Row:
    eligible = [0 if i in forbidden else g for i, g in enumerate(labels)]
    result = metrics(ids[:5], eligible)
    return dict(result, size=len(ids), violations=sorted(set(ids) & forbidden),
                solved=any(g >= 2 for g in result["grades"]) if result["n"] else not ids)


def summary(rows: list[Row]) -> Row:
    full = [r for r in rows if r["n"] >= 5]
    few = [r for r in rows if 0 < r["n"] < 5]
    none = [r for r in rows if not r["n"]]
    return {
        "groups": [len(full), len(few), len(none)],
        "precision": mean(r["precision"] for r in full) if full else None,
        "recall": mean(r["recall"] for r in few) if few else None,
        "empty": mean(not r["size"] for r in none) if none else None,
        "solved": sum(r["solved"] for r in rows),
        "violations": sum(len(r["violations"]) for r in rows),
    }


async def search(
    events: list[Event], encoder: Encoder, refs: list[Row], *,
    filters: list[Row] | None = None,
) -> list[Row]:
    world = World(events, now=NOW)
    rows = []
    answers = filters if filters is not None else json.loads(ANSWERS.read_text())
    phrases = [a["phrase"] for a in answers] if filters is not None else QUERIES
    for i, (q, answer) in enumerate(zip(phrases, answers, strict=True)):
        assert answer["phrase"] == q
        limits: dict[str, str] = {}
        task = i if filters is not None else i % len(profiles)
        if filters is None and i >= len(PHRASES):
            _, limits, task = DATA["constraints"][i - len(PHRASES)]
        forbidden = {j for j, e in enumerate(events)
                     if any(getattr(e, key) != value for key, value in limits.items())}
        labels = [r["labels"][task] if task is not None else 3 for r in refs]
        model = cast(LLMGateway, Replay(answer["answer"]))
        start = perf_counter()
        result = await NlSearch(model, world, FixedClock(NOW), world.cache, encoder).execute(q)
        elapsed = (perf_counter() - start) * 1000
        ids = [int(e.id or 0) - 1 for e in result.results]
        expected = dict(limits)
        if "date" in expected:
            expected["date_from"] = expected["date_to"] = expected.pop("date")
        row = grade(ids, labels, forbidden)
        row.update(mode=result.mode, ms=round(elapsed, 2), filters=result.filters,
                   missing=[k for k, v in expected.items() if result.filters.get(k) != v],
                   ordered=ids == sorted(ids) if task is None else None)
        rows.append(row)
    return rows


async def intent(
    events: list[Event], encoder: Encoder, refs: list[Row], mode: str, *,
    phrases: list[str] | None = None,
) -> list[Row]:
    world = World(events, now=NOW)
    if mode != "cold":
        world.user.profile.interests = ["backend"]
        world.user.profile.anti_interests = ["backend"] if mode == "blocked" else []
        if mode == "blocked":
            world.user.profile.interests = ["frontend"]
        world.user.profile.embedding = await encoder.embed_text(
            profile_embedding_text(world.user.profile)
        )
        world.user.embedding = world.user.profile.embedding
    forbidden = {i for i, e in enumerate(events) if mode == "blocked"
                 and "backend" in set(map(skill_code, e.topics + e.tech_stack))}
    feed = GetRecommendations(world.uow, world, HybridRanker(), world.cache, FixedClock(NOW),
                              RecommenderConfig(), ScoringWeights(), encoder=encoder)
    await feed.execute(USER_ID)
    key = recommendation_cache_key(USER_ID)
    state, cached = deepcopy(world.user), await world.cache.get(key)
    assert cached
    rows = []
    for i, phrase in enumerate(PHRASES if phrases is None else phrases):
        start = perf_counter()
        items = await feed.execute(USER_ID, intent=phrase, new_topic=mode in ("new", "blocked"))
        elapsed = (perf_counter() - start) * 1000
        assert world.user == state and await world.cache.get(key) == cached
        labels = [r["labels"][i if phrases is not None else i % len(profiles)] for r in refs]
        ids = [x.event_id - 1 for x in items]
        row = grade(ids, labels, forbidden)
        if phrases is not None:
            row["ids"] = ids
        rows.append(dict(row, ms=round(elapsed, 2)))
    return rows


async def scheduled(encoder: Encoder, data: list[dict[str, str]]) -> list[Event]:
    events, _ = await catalog(Meter(False), encoder, data)
    for i, e in enumerate(events):
        e.start_at = NOW + timedelta(days=1 + i // 25, minutes=45 * (i % 25))
        e.date = e.start_at.date().isoformat()
        e.format, e.city, e.event_type = (
            ("offline", "moscow", "conference") if i % 2 else ("online", "any", "webinar")
        )
    return events


async def main(baseline: bool) -> None:
    data = inputs()
    refs = json.loads((ROOT / "machine.json").read_text())
    assert [r["hash"] for r in refs] == [sha256(json.dumps(c).encode()).hexdigest() for c in data]
    encoder = Encoder()
    events = await scheduled(encoder, data)
    queries = await search(events, encoder, refs)
    output = {"search": queries[:len(PHRASES)], "constraints": queries[len(PHRASES):]}
    for mode in ("cold", "profile", "new", "blocked"):
        output[mode] = await intent(events, encoder, refs, mode)
    for k, rows in output.items():
        print(k, summary(rows))
    file = ROOT / ("request_before.json" if baseline else "request_after.json")
    with file.open("x" if baseline else "w") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=1)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true")
    asyncio.run(main(parser.parse_args().baseline))
