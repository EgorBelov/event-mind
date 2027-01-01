"""Replay saved calls through actual query use cases, compare top five."""
import asyncio
import json
import sys
from typing import Any, cast

from eval.agent.world import USER_ID, World
from eval.feed import absence_labels
from eval.feed.collect import ROOT, Meter, inputs
from eval.feed.compare import NOW, catalog
from eval.feed.request_check import Replay, scheduled
from eval.feed.request_labels import ANSWERS, DATA, extract
from eval.feed.utility_check import CLOCK, ENC, WEIGHTS, ids
from eval.feed.utility_data import HOME, Series, check, source_cards
from eventmind.application.ports.llm import LLMGateway, StructuredResult
from eventmind.application.recommender.config import RecommenderConfig
from eventmind.application.recommender.ranker import HybridRanker
from eventmind.application.recommender.use_cases import GetRecommendations
from eventmind.application.recommender.utility import QueryUtility
from eventmind.application.search.config import SearchConfig
from eventmind.application.search.use_cases import NlSearch


class Recorded:
    def __init__(self, meter: Meter, name: str):
        self.meter = meter
        self.name = name
        self.ok = False

    async def structured_output_result(self, msg: Any, schema: Any, **kw: Any) -> Any:
        value = await self.meter.call(self.name, msg, schema)
        self.ok = True
        return StructuredResult(value, "deepseek:deepseek-v4-flash")


async def run(live: bool) -> None:
    await check(live)
    conditions = Series(HOME / "conditions_v3", live, 32)
    conditions.used += 440000
    results = []
    for split in ("dev", "test"):
        data = json.loads((ROOT / f"utility_{split}.json").read_text())["output"]
        meter = Meter(False, directory=HOME / (split + "_keys"))
        if split == "dev":
            events = await scheduled(ENC, inputs())
            answers = json.loads(ANSWERS.read_text())
            new_cases = json.loads((ROOT / "utility_queries.json").read_text())
            prior = json.loads((ROOT / "utility_conditions_v2.json").read_text())["answers"]
            more = [{"answer": prior[str(i)]} for i in range(len(new_cases))]
            transfer = json.loads((ROOT / "utility_transfer.json").read_text())
            queries = [r[0] for r in transfer]
            more.extend([await extract(conditions, i, queries) for i in range(len(queries))])
            new_cases.extend(transfer)
            for i, (q, limits, col) in enumerate(DATA["constraints"] + new_cases):
                gateway = Recorded(conditions, f"conditions/{i}")
                world = World(events, now=NOW)
                model = cast(LLMGateway, Replay((answers + more)[16 + i]["answer"]))
                search = NlSearch(model, world, CLOCK, world.cache, ENC,
                                  config=SearchConfig(review_filtered=True),
                                  utility=QueryUtility(cast(LLMGateway, gateway), world.cache))
                result = await search.execute(q)
                found = result.results
                expected = dict(limits)
                if "date" in expected:
                    expected["date_from"] = expected["date_to"] = expected.pop("date")
                missing = [k for k, v in expected.items() if result.filters.get(k) != v]
                assert all(getattr(e, k) == v for e in found for k, v in limits.items())
                allowed = [e for e in events if all(getattr(e, k) == v for k, v in limits.items())]
                labels = json.loads((ROOT / "machine.json").read_text())
                useful = {j for j in ids(allowed) if col is None or labels[j]["labels"][col] >= 2}
                solved = bool(useful.intersection(ids(found))) if useful else not found
                results.append({"ids": ids(found), "solved": solved and not missing,
                                "missing": missing, "reviewed": gateway.ok})
        else:
            events, _ = await catalog(Meter(False, directory=HOME / "blind"), ENC, source_cards())
            answers = json.loads((ROOT / "utility_blind.json").read_text())["filters"]
        for key, group in data.items():
            if key in ("feed", "switch"):
                continue
            queries = json.loads(absence_labels.LABELS.read_text())["filters"] if key.endswith(
                "_rare") else answers
            for i, row in enumerate(group["rows"]):
                world = World(events, now=NOW)
                world.user.profile.interests = ["backend"]
                gateway = Recorded(meter, row["name"])
                utility = QueryUtility(cast(LLMGateway, gateway), world.cache)
                query = queries[i]["phrase"]
                if key.startswith("task"):
                    feed = GetRecommendations(world.uow, world, HybridRanker(), world.cache, CLOCK,
                                              RecommenderConfig(), WEIGHTS, encoder=ENC,
                                              utility=utility)
                    top = [e.event_id-1 for e in await feed.execute(USER_ID, intent=query)][:5]
                else:
                    model = cast(LLMGateway, Replay(queries[i]["answer"]))
                    search = NlSearch(model, world, CLOCK, world.cache, ENC, utility=utility)
                    top = ids((await search.execute(query)).results)
                assert gateway.ok or not row["pool"], (split, row["name"])
                assert top == row["scores"]["flash"]["top"], (split, row["name"], top)
            print(split, key, len(group["rows"]), flush=True)
    (ROOT / "utility_conditions_v3.json").write_text(json.dumps({
        "rows": results, "usage": conditions.usage(),
        "answers": {k: v["answer"] for k, v in conditions.history.items()},
    }, indent=2))


if __name__ == "__main__":
    asyncio.run(run("--live" in sys.argv))
