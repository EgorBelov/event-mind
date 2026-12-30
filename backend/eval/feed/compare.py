"""Offline cold feed comparison. IDs in the report are zero-based source positions."""

import asyncio
import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from math import log2
from statistics import mean, median
from time import perf_counter
from typing import Any

from eval.agent.world import USER_ID, FixedClock, World
from eval.feed.collect import ROOT, Meter, inputs, profiles
from eval.feed.extract import extract
from eval.transfer.retrieval import encode
from eventmind.application.ingestion.normalizer import NormalizedResult
from eventmind.application.ingestion.schemas import Subject
from eventmind.application.ingestion.use_cases import event_embedding_text
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.meaning import build_meaning
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import GetRecommendations
from eventmind.domain.events.entities import Event
from eventmind.domain.recommender.scoring import cosine_similarity
from eventmind.domain.recommender.user_model import UserProfile, profile_embedding_text
from eventmind.domain.recommender.weights import ScoringWeights

NOW = datetime(2030, 1, 1, tzinfo=UTC)


class Local:
    dimension = 384
    model_version = "minilm-onnx"

    async def embed_text(self, text: str) -> list[float]:
        return list(encode(text).tolist())

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [await self.embed_text(t) for t in texts]


def metrics(top: list[int], labels: list[int]) -> dict[str, Any]:
    def dcg(values: list[int]) -> float:
        return float(sum((2**v - 1) / log2(i + 2) for i, v in enumerate(values)))

    assert len(top) <= 5 and len(set(top)) == len(top)
    n = sum(v >= 2 for v in labels)
    grades = [labels[i] for i in top]
    hits = sum(v >= 2 for v in grades)
    ideal = dcg(sorted(labels, reverse=True)[:5])
    return {
        "top": top,
        "grades": grades,
        "n": n,
        "precision": hits / 5,
        "recall": hits / n if n else None,
        "ndcg": dcg(grades) / ideal if ideal else None,
    }


async def catalog(
    m: Meter, enc: Local, cards: list[dict[str, str]]
) -> tuple[list[Event], list[list[float]]]:
    events = []
    originals = []
    for i, row in enumerate(cards):
        fields = await extract(m, i, row)
        fields["subjects"] = [Subject(**x) for x in fields["subjects"]]
        a = NormalizedResult(**fields)
        meaning = await build_meaning(enc, row["title"], row["text"], a)
        originals.append(meaning.raw_vector)
        title = a.title or row["title"]
        desc = a.description or row["text"]
        events.append(
            Event(
                id=i + 1,
                title=title,
                description=desc,
                format="online",
                city="any",
                level="any",
                date="2030-01-02",
                start_at=NOW + timedelta(days=1),
                source="audit",
                topics=a.semantic_topics,
                tech_stack=a.tech_stack,
                quality_score=a.quality_score,
                hype_score=a.hype_score,
                embedding=await enc.embed_text(event_embedding_text(title, desc, a.summary)),
                meaning=meaning.model_dump(),
            )
        )
    return events, originals


async def run(ablation: bool = False) -> None:
    refs = json.loads((ROOT / "machine.json").read_text())
    m = Meter(False)
    enc = Local()
    cards = inputs()
    assert [r["hash"] for r in refs] == [
        sha256(json.dumps(row).encode()).hexdigest() for row in cards
    ]
    start = perf_counter()
    events, originals = await catalog(m, enc, cards)
    elapsed = perf_counter() - start
    results: dict[str, Any] = {}
    for arm in ["H2"] if ablation else ["current", "text", "H1"]:
        rows = []
        for j, (goal, interests) in enumerate(profiles):
            profile = UserProfile(USER_ID, goals=[goal], interests=interests)
            user = await enc.embed_text(profile_embedding_text(profile))
            w = World(events, now=NOW)
            w.user.profile = profile
            w.user.embedding = user
            feed = GetRecommendations(
                w.uow,
                w,
                HybridRanker(),
                w.cache,
                FixedClock(NOW),
                RecommenderConfig(
                    result_limit=5, semantic_profile=arm == "H1", encoder_version=enc.model_version
                ),
                ScoringWeights(),
            )
            start = perf_counter()
            if arm == "H2":
                from eval.feed.center import centered

                ids = await centered(events, profile, user)
            elif arm == "text":
                ids = sorted(
                    range(len(events)), key=lambda i: -cosine_similarity(user, originals[i])
                )[:5]
            else:
                ids = [item.event_id - 1 for item in await feed.execute(USER_ID)]
            ms = round(1000 * (perf_counter() - start), 3)
            rows.append(dict(metrics(ids, [x["labels"][j] for x in refs]), ms=ms))
        full = [r for r in rows if r["n"] >= 5]
        results[arm] = {
            "profiles": rows,
            "full": {k: mean(r[k] for r in full) for k in ("precision", "recall", "ndcg")},
            "median_ms": median(r["ms"] for r in rows),
        }
        print(
            arm,
            results[arm]["full"],
            results[arm]["median_ms"],
            [(r["n"], r["grades"]) for r in rows],
        )
    bills = {}
    for part in ["judge", "event"]:
        calls = [x for k, x in m.history.items() if k.startswith(part + "/")]
        bills[part] = {
            "count": len(calls),
            "tokens": [sum(x["tokens"][i] for x in calls) for i in range(2)],
            "micro": sum(x["micro"] for x in calls),
            "median_s": median(x["seconds"] for x in calls if x["seconds"]),
        }
    votes = [v for r in refs for v in r["votes"]]
    report = {
        "cost": bills,
        "offline_prepare_s": elapsed,
        "disputed": sum(len(v) == 3 for v in votes),
        "binary_disputed": sum((v[0] >= 2) != (v[1] >= 2) for v in votes),
        "results": results,
    }
    (ROOT / ("center.json" if ablation else "report.json")).write_text(json.dumps(report, indent=2))
    print(bills, report["disputed"], report["binary_disputed"])


if __name__ == "__main__":
    import sys

    asyncio.run(run("--center" in sys.argv))
