"""Replay the archived feed, isolating candidate coverage and tie-breaking."""

import asyncio
import json
from itertools import zip_longest
from statistics import mean

from eval.agent.world import USER_ID
from eval.feed import switch_labels
from eval.feed.collect import ROOT, Meter
from eval.feed.compare import NOW, catalog
from eval.feed.pivot import pivot
from eval.feed.request_check import grade
from eval.feed.utility_check import ENC, feed_pool, ids, profile, summary
from eval.feed.utility_data import FRESH, HOME, Row, source_cards
from eventmind.domain.recommender.user_model import UserProfile

METHODS = ("hybrid", "goal", "alternate")


def pools(
    old: UserProfile, new: UserProfile, base: list[int], goal: list[int]
) -> dict[str, list[int]]:
    if not pivot(old, new):
        return dict.fromkeys(METHODS, base)
    mixed = dict.fromkeys(x for pair in zip_longest(goal, base) for x in pair if x is not None)
    return {"hybrid": base, "goal": goal, "alternate": list(mixed)[:20]}


def coverage(rows: list[Row], method: str) -> Row:
    scarce = [r for r in rows if 0 < r["n"] < 5]
    return {
        "hits": sum(r["hits"][method] for r in rows),
        "five": sum(r["hits"][method] >= 5 for r in rows),
        "scarce": mean(r["hits"][method] / r["n"] for r in scarce) if scarce else 1,
    }


def eligible(report: Row, method: str) -> bool:
    for group in report.values():
        base = group["coverage"]["hybrid"]
        challenger = group["coverage"][method]
        if any(challenger[k] < base[k] for k in base):
            return False
    return True


def replay(saved: Row, goal: list[int], labels: list[int], excluded: set[int]) -> Row:
    assert not saved["fallback"]
    votes = saved["votes"]
    pool = saved["pool"]
    assert len(votes) == len(pool)
    grades = {i: votes[str(j + 1)] for j, i in enumerate(pool)}
    accepted = [i for i in pool if grades[i] >= 2]
    base = sorted(accepted, key=lambda i: -grades[i])
    assert grade(base, labels, excluded) == saved["scores"]["flash"]
    position = {i: j for j, i in enumerate(goal)}
    order = sorted(base, key=lambda i: (-grades[i], position.get(i, len(goal))))
    return {"flash": saved["scores"]["flash"], "tie": grade(order, labels, excluded)}


async def run() -> None:
    report: Row = {}
    for split in ("dev", "test"):
        if split == "dev":
            cases, cards = switch_labels.CASES, switch_labels.cards()
            refs = json.loads(switch_labels.LABELS.read_text())
            directory = switch_labels.PATH
        else:
            cases, cards = FRESH, source_cards()
            refs = json.loads((ROOT / "utility_blind.json").read_text())["votes"]
            directory = HOME / "blind"
        events, _ = await catalog(Meter(False, directory=directory), ENC, cards)
        archive = json.loads((ROOT / f"utility_{split}.json").read_text())
        previous = archive["output"]["switch"]["rows"]
        rows = []
        for j, saved in enumerate(previous):
            world, base, excluded = await feed_pool(events, refs, cases, j, "switch", False)
            assert ids(base) == saved["pool"]
            current = world.user.profile
            target = await ENC.embed_text(" ".join(current.goals))
            goal = await world.generate(
                user_embedding=target,
                city=world.user.city,
                now=NOW,
                limit=20,
                exclude_interacted_by=USER_ID,
                excluded_topics=tuple(current.anti_interests),
                require_embedding=True,
            )
            options = pools(profile(cases[j ^ 1]), current, ids(base), ids(goal))
            labels = [r["labels"][j] for r in refs]
            good = {i for i, g in enumerate(labels) if g >= 2} - excluded
            assert len(good) == saved["scores"]["hybrid"]["n"]
            for order in options.values():
                assert not excluded.intersection(order) and len(set(order)) == len(order)
            hits = {k: len(good.intersection(v)) for k, v in options.items()}
            rows.append({"n": len(good), "hits": hits, "orders": options})
            rows[-1]["scores"] = replay(saved, options["goal"], labels, excluded)
        stats = {m: coverage(rows, m) for m in METHODS}
        print(split, stats, flush=True)
        report[split] = {"coverage": stats, "rows": rows, "ranking": summary(rows)}
        print(report[split]["ranking"])
    (ROOT / "change_pool.json").write_text(json.dumps(report, separators=(",", ":")))
    passed = [m for m in METHODS[1:] if eligible(report, m)]
    print("Eligible", passed)


if __name__ == "__main__":
    asyncio.run(run())
