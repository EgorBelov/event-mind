"""Offline diagnostic only. Both samples have been opened."""
import asyncio
import json

from eval.feed import regular_labels, switch_labels
from eval.feed.collect import ROOT, Meter, inputs
from eval.feed.compare import catalog
from eval.feed.request_check import Encoder
from eval.feed.utility_data import FRESH, HOME, Row, source_cards
from eventmind.domain.events.labels import skill_code
from eventmind.domain.recommender.scoring import cosine_similarity
from eventmind.domain.search.fusion import reciprocal_rank_fusion


async def run() -> None:
    enc = Encoder()
    report: Row = {}
    for split in ("dev", "test"):
        data = json.loads((ROOT / f"utility_{split}.json").read_text())["output"]
        for key in ("feed", "switch"):
            if split == "test":
                events, raw = await catalog(Meter(False, directory=HOME / "blind"), enc,
                                            source_cards())
                votes = json.loads((ROOT / "utility_blind.json").read_text())["votes"]
                cases = FRESH
            elif key == "switch":
                events, raw = await catalog(Meter(False, directory=switch_labels.PATH), enc,
                                            switch_labels.cards())
                votes = json.loads(switch_labels.LABELS.read_text())
                cases = switch_labels.CASES
            else:
                events, raw = await catalog(Meter(False), enc, inputs())
                votes = json.loads(regular_labels.LABELS.read_text())
                cases = regular_labels.CASES
            rows = []
            for j, r in enumerate(data[key]["rows"]):
                case = cases[j]
                q = await enc.embed_text(case[5])
                previous = j if key == "feed" else j ^ 1
                history = case[6] if split == "dev" and key == "feed" else [
                    i for i, v in enumerate(votes) if v["labels"][previous] >= 2
                ][:2]
                anti = set(map(skill_code, case[4]))
                pool = [i for i, e in enumerate(events) if i not in history and
                        not anti.intersection(map(skill_code, e.topics + e.tech_stack))]
                direct = sorted(pool, key=lambda i: -cosine_similarity(q, raw[i]))
                norm = sorted(pool, key=lambda i: -cosine_similarity(q, events[i].embedding))
                hybrid = r["pool"]
                assert set(hybrid).issubset(pool)
                merged = [k for k, _ in reciprocal_rank_fusion([hybrid, direct[:20]])]
                orders = {"original": direct, "normalized": norm, "hybrid": hybrid, "rrf": merged}
                relevant = {i for i in pool if votes[i]["labels"][j] >= 2}
                assert len(relevant) == r["scores"]["hybrid"]["n"]
                rows.append({"n": len(relevant), **{
                    k: len(relevant.intersection(order[:20])) for k, order in orders.items()
                }})
            report[split + "_" + key] = rows
            print(split, key, {k: (sum(r[k] for r in rows), sum(r[k] >= 5 for r in rows))
                               for k in rows[0]}, flush=True)
    (ROOT / "utility_pool.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    asyncio.run(run())
