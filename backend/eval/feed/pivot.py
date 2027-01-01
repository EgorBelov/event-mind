"""Локальное сравнение переходов без перезаписи истории в приложении."""
import asyncio
import json
from hashlib import sha256

from eval.agent.world import World
from eval.feed.collect import ROOT, Meter, inputs
from eval.feed.compare import catalog
from eval.feed.regular import Row
from eval.feed.switch import Cached, evaluate
from eval.feed.switch_labels import CASES, LABELS, PATH, cards
from eventmind.domain.events.labels import skill_code
from eventmind.domain.recommender.bayesian import PRIOR_ALPHA, PRIOR_BETA
from eventmind.domain.recommender.user_model import UserProfile


def pivot(before: UserProfile, after: UserProfile) -> bool:
    old = set(map(skill_code, before.interests)) - {""}
    new = set(map(skill_code, after.interests)) - {""}
    left = {g.strip().casefold() for g in before.goals} - {""}
    right = {g.strip().casefold() for g in after.goals} - {""}
    return bool(old and new and left and right and old.isdisjoint(new) and left.isdisjoint(right))


def suppress_previous_topics(world: World, before: UserProfile) -> None:
    # В этом сценарии все сигналы записаны до правки. Меняем только копию в памяти.
    if pivot(before, world.user.profile):
        world.user.stats = {
            k: (PRIOR_ALPHA, b) for k, (_, b) in world.user.stats.items() if b > PRIOR_BETA
        }


def reset_vector(world: World, before: UserProfile) -> None:
    world.user.embedding = world.user.profile.embedding


async def run(source: str) -> Row:
    dev = source == "devoxx"
    data = cards()[:30] if dev else inputs()[:40]
    cases = CASES if dev else json.loads((ROOT / "pivot.json").read_text())
    refs = json.loads((LABELS if dev else ROOT / "pivot_votes.json").read_text())[:len(data)]
    assert [r["hash"] for r in refs] == [sha256(json.dumps(c).encode()).hexdigest() for c in data]
    encoder = Cached()
    events, _ = await catalog(Meter(False, directory=PATH) if dev else Meter(False), encoder, data)
    output: Row = {}
    for mode in ("switch", "stable"):
        for name, edit in (("current", None), ("candidate", suppress_previous_topics),
                           ("vector", reset_vector)):
            if name == "vector" and (not dev or mode != "switch"):
                continue
            result = await evaluate(events, encoder, refs, mode, cases=cases, after_edit=edit)
            print(source, mode, name, result["eligible"], result["mean"], flush=True)
            assert result["violations"] == 0
            if dev and mode == "switch" and name == "current":
                report = json.loads((ROOT / "switch_devoxx.json").read_text())
                assert result["profiles"] == report["switch"]["profiles"]
            if mode == "stable" and name == "candidate":
                assert result["profiles"] == output["stable_current"]["profiles"]
            output[f"{mode}_{name}"] = result
    return output


async def main() -> None:
    for source in ("devoxx", "highload"):
        result = await run(source)
        path = ROOT / f"pivot_{source}.json"
        path.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
