"""Reconstruct the archived ranker inputs in a private local scratch directory."""

import asyncio
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from eval.feed import regular_labels, switch_labels, transfer_check
from eval.feed.collect import ROOT, Meter, inputs
from eval.feed.compare import NOW, catalog
from eval.feed.regular import Repeatable
from eval.feed.utility_check import ENC, feed_pool, ids
from eval.feed.utility_data import FRESH, HOME, Row, source_cards
from eventmind.application.recommender.ranker import ScoredEvent, _active_stats
from eventmind.domain.recommender.scoring import cosine_similarity


class Capture(Repeatable):
    def rank(self, *args: Any, **kwargs: Any) -> list[ScoredEvent]:
        self.user, self.events, self.stats = args
        return super().rank(*args, **kwargs)

    def capture(self, profile: list[float] | None) -> Row:
        assert all(not e.series_slug and e.semantic is None for e in self.events)
        stats = _active_stats(self.stats)
        base = [self.explain(self.user, e, stats, now=NOW) for e in self.events]
        personal = replace(self.user, embedding=profile)
        draws = []
        for seed in range(20):
            rng = random.Random(seed)
            draws.append(
                [
                    self._breakdown(self.user, e, stats, now=NOW, rng=rng)["bayesian"]
                    for e in self.events
                ]
            )
        return {
            "index": [e.id - 1 for e in self.events],
            "parts": base,
            "draws": draws,
            "profile": [self.explain(personal, e, stats, now=NOW)["cosine"] for e in self.events],
        }


async def run(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for split in ("transfer", "dev", "test"):
        source = "transfer_rank" if split == "transfer" else f"utility_{split}"
        archive = json.loads((ROOT / f"{source}.json").read_text())["output"]
        for mode in ("feed", "switch"):
            if split == "transfer":
                cases = transfer_check.CASES
                cards = json.loads((transfer_check.STORE / "cards.json").read_text())
                meter = Meter(False, directory=transfer_check.STORE / "rank")
                refs = json.loads((ROOT / "transfer_blind.json").read_text())["votes"]
            elif split == "test":
                cases = FRESH
                cards = source_cards()
                meter = Meter(False, directory=HOME / "blind")
                refs = json.loads((ROOT / "utility_blind.json").read_text())["votes"]
            elif mode == "feed":
                cases = regular_labels.CASES
                cards = inputs()
                meter = Meter(False)
                refs = json.loads(regular_labels.LABELS.read_text())
            else:
                cases = switch_labels.CASES
                cards = switch_labels.cards()
                meter = Meter(False, directory=switch_labels.PATH)
                refs = json.loads(switch_labels.LABELS.read_text())
            assert [r["hash"] for r in refs] == [
                transfer_check.digest(json.dumps(c)) for c in cards
            ]
            events, _ = await catalog(meter, ENC, cards)
            rows = []
            for j, saved in enumerate(archive[mode]["rows"]):
                ranker = Capture(0)
                world, base, excluded = await feed_pool(
                    events, refs, cases, j, mode, split == "dev" and mode == "feed", ranker=ranker
                )
                assert ids(base) == saved["pool"]
                row = ranker.capture(world.user.profile.embedding)
                assert not excluded.intersection(row["index"])
                good = [k for k, r in enumerate(refs) if r["labels"][j] >= 2 and k not in excluded]
                assert len(good) == saved["scores"]["hybrid"]["n"]
                goal = await ENC.embed_text(" ".join(world.user.profile.goals))
                subjects = {}
                for k in row["index"]:
                    vectors = (events[k].meaning or {}).get("subject_vectors", [])
                    if vectors:
                        subjects[k] = max(cosine_similarity(goal, v) for v in vectors)
                by_subject = sorted(subjects, key=subjects.__getitem__, reverse=True)
                rows.append(dict(row, good=good, base=ids(base), subjects=by_subject))
            name = split + "_" + mode
            similarity = [
                [cosine_similarity(a.embedding, b.embedding) for b in events] for a in events
            ]
            (path / f"{name}.json").write_text(json.dumps({"similarity": similarity, "rows": rows}))
            print(name, len(rows), "verified", flush=True)


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1])))
