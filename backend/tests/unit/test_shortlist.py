import json

from eval.feed.collect import ROOT
from eval.feed.shortlist import METHODS, aggregate, complete, components


def test_completion_preserves_head_and_never_extends_eligible_set() -> None:
    base = [1, 2, 3, 4, 5, 6, 7, 8]
    head = [4, 3, 8, 7, 2]
    assert complete(head, base, []) == [*head, 1, 5, 6]
    assert complete(head, base, [9, 8, 6, 6, 3]) == [*head, 1, 6, 5]
    assert complete([], [], [1]) == []


def test_ablation_leaves_other_draws_unchanged() -> None:
    row = {"index": [5], "parts": [{"cosine": 1, "bayesian": 2}], "draws": [[3]], "profile": [4]}
    assert components(row, 0, "no_cosine")[5] == {"cosine": 0, "bayesian": 3}
    assert components(row, 0, "profile")[5] == {"cosine": 4, "bayesian": 3}
    assert components(row, 0, "mean")[5] == {"cosine": 1, "bayesian": 2}


def test_archived_pools_match_the_first_seed_and_reproduce_aggregates() -> None:
    report = json.loads((ROOT / "shortlist.json").read_text())
    total = 0
    for name in ("dev", "test", "transfer"):
        source = "transfer_rank" if name == "transfer" else f"utility_{name}"
        old = json.loads((ROOT / f"{source}.json").read_text())["output"]
        for mode in ("feed", "switch"):
            group = report[f"{name}_{mode}"]
            for row, control in zip(group["rows"], old[mode]["rows"], strict=True):
                total += 1
                assert row["n"] == control["scores"]["hybrid"]["n"]
                assert row["hits"]["hybrid"][0] == row["n"] - len(control["lost_before"])
                assert set(map(int, row["missed"])) == set(control["lost_before"])
                assert all(
                    len(v) == 20 and all(0 <= n <= min(20, row["n"]) for n in v)
                    for v in row["hits"].values()
                )
            assert group["summary"] == {m: aggregate(group["rows"], m) for m in METHODS}
    assert total == 60
