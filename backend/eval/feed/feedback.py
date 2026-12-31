"""Парная диагностика обычной ленты, только локальные сохранённые данные."""
import asyncio
import json
from contextlib import ExitStack
from hashlib import sha256
from unittest.mock import patch

from eval.feed.collect import ROOT, Meter, inputs
from eval.feed.compare import Local, catalog
from eval.feed.regular import Row, evaluate
from eval.feed.regular_labels import LABELS
from eventmind.application.recommender import ranker, use_cases
from eventmind.domain.recommender.bayesian import posterior_mean


def without_time(result: Row) -> Row:
    return {k: v for k, v in result.items() if k != "median_ms"}


async def main() -> None:
    cards = inputs()
    refs = json.loads(LABELS.read_text())
    assert [r["hash"] for r in refs] == [sha256(json.dumps(c).encode()).hexdigest() for c in cards]
    encoder = Local()
    events, _ = await catalog(Meter(False), encoder, cards)
    baseline = json.loads((ROOT / "regular_report.json").read_text())["history"]
    output = {}
    context = use_cases.build_user_context
    for mode in ("history", "mean", "no_bayes", "declared", "original_vector"):
        with ExitStack() as stack:
            if mode == "mean":
                stack.enter_context(patch.object(
                    ranker, "thompson_score",
                    lambda stats, topics, *, rng: posterior_mean(stats, topics),
                ))
            elif mode == "no_bayes":
                stack.enter_context(patch.object(ranker, "thompson_score", return_value=0.0))
            elif mode == "declared":
                stack.enter_context(patch.object(
                    use_cases, "build_user_context",
                    lambda prefs, stats, **kw: context(prefs, {}, **kw),
                ))
            result = await evaluate(
                events, encoder, refs, True, reset_vector=mode == "original_vector"
            )
        if mode == "history":
            assert without_time(result) == without_time(baseline)
        assert [p["n"] for p in result["profiles"]] == [p["n"] for p in baseline["profiles"]]
        print(mode, result["mean"], result["violations"], flush=True)
        output[mode] = result
    (ROOT / "feedback_report.json").write_text(json.dumps(output, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
