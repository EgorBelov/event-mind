"""Pairwise isolation of candidate losses. No live calls."""
import asyncio
import json
from typing import Any

from eval.feed.absence_labels import LABELS, QUESTIONS
from eval.feed.collect import ROOT, Meter, inputs
from eval.feed.compare import catalog
from eval.feed.request_check import Encoder
from eval.feed.request_labels import PHRASES
from eval.feed.utility_data import FRESH, HOME, source_cards
from eventmind.domain.recommender.intent import MIN_SIMILARITY
from eventmind.domain.recommender.scoring import cosine_similarity


async def diagnostic(fresh: bool) -> dict[str, Any]:
    enc = Encoder()
    name = "test" if fresh else "dev"
    results = json.loads((ROOT / f"utility_{name}.json").read_text())["output"]
    meter = Meter(False, directory=HOME / "blind") if fresh else Meter(False)
    events, vectors = await catalog(meter, enc, source_cards() if fresh else inputs())
    out: dict[str, Any] = {}
    for key, group in results.items():
        rows = group["rows"]
        out[key] = {k: sum(len(r[k]) for r in rows) for k in ("lost_before", "rejected", "below")}
        out[key]["useful"] = sum(r["scores"]["flash"]["n"] for r in rows)
        out[key]["fallback"] = sum(r["fallback"] for r in rows)
        if key in ("feed", "switch"):
            continue
        if fresh:
            refs = json.loads((HOME / "blind.json").read_text())["votes"]
            qs = [r[j] for j in (5, 6) for r in FRESH]
        elif key.endswith("_rare"):
            refs = json.loads(LABELS.read_text())["votes"]
            qs = QUESTIONS
        else:
            refs = json.loads((ROOT / "machine.json").read_text())
            qs = PHRASES
        pairs = []
        for j, q in enumerate(qs):
            query = await enc.embed_text(q)
            raw = [cosine_similarity(query, v) for v in vectors]
            norm = [cosine_similarity(query, e.embedding) for e in events]
            before = sorted(range(len(events)), key=lambda i: -raw[i])[:20]
            after = sorted(range(len(events)), key=lambda i: -norm[i])[:20]
            col = j if key.endswith("_rare") else j % 8 + (8 if fresh else 0)
            for i, ref in enumerate(refs):
                if ref["labels"][col] >= 2:
                    pairs.append({"query": j, "event": i, "original": i in before,
                                  "normalized": i in after, "low": norm[i] < MIN_SIMILARITY,
                                  "candidate": i in rows[j]["pool"]})
        assert len(pairs) == out[key]["useful"]
        out[key]["pairs"] = pairs
    return out


async def main() -> None:
    data = {"dev": await diagnostic(False), "test": await diagnostic(True)}
    (ROOT / "utility_losses.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    asyncio.run(main())
