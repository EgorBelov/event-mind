"""Локализация потерь разовой выдачи, без изменения модели."""

import asyncio
import json
from hashlib import sha256

from eval.feed.absence_labels import LABELS, QUESTIONS
from eval.feed.collect import ROOT, inputs
from eval.feed.request_check import Encoder, scheduled
from eventmind.application.ports.recommender import UserPrefs
from eventmind.application.recommender.use_cases import build_user_context, event_to_features
from eventmind.domain.recommender.intent import rank_intent
from eventmind.domain.recommender.scoring import cosine_similarity


async def main() -> None:
    data = inputs()
    refs = json.loads(LABELS.read_text())["votes"]
    assert [r["hash"] for r in refs] == [sha256(json.dumps(c).encode()).hexdigest() for c in data]
    archive = json.loads((ROOT / "absence_new.json").read_text())
    encoder = Encoder()
    events = await scheduled(encoder, data)
    features = list(map(event_to_features, events))
    rows = []
    for j, phrase in enumerate(QUESTIONS):
        query = await encoder.embed_once(phrase)
        sims = [cosine_similarity(query, e.embedding) for e in events]
        order = sorted(range(len(events)), key=lambda i: (-sims[i], i))
        for mode, interests in (("cold", []), ("profile", ["backend"])):
            user = build_user_context(UserPrefs(interests=interests), {})
            ranked = [i - 1 for i in rank_intent(user, features, query)]
            assert ranked[:20] == archive[j]["arms"][mode]["ids"]
            for i, ref in enumerate(refs):
                if ref["labels"][j] >= 2:
                    rows.append(
                        {
                            "mode": mode,
                            "question": j,
                            "event": i,
                            "cosine": sims[i],
                            "raw_position": order.index(i) + 1,
                            "position": ranked.index(i) + 1 if i in ranked else None,
                        }
                    )
    (ROOT / "positions.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
