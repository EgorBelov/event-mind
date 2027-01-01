"""Достижимость замены и покрытия недели за границей обычного пула."""
import json
from itertools import product

from eval.feed.boundaries import LIMITS, OPTIONS, replacement, week
from eval.feed.collect import ROOT


async def test_replacements_and_plans_at_candidate_limit() -> None:
    swaps = [await replacement(n, r, o) for n, r, o in product(LIMITS, OPTIONS, (-1, 0, 1))]
    plans = [await week(*args) for args in product(LIMITS, (60, 120), (0, 15), (True, False))]
    assert all(bool(r["valid"]) == bool(r["found"]) for r in swaps)
    assert all(r["achieved"] == r["optimum"] for r in plans)
    assert json.loads((ROOT / "boundaries_after.json").read_text()) == {
        "replacement": swaps, "week": plans,
    }
