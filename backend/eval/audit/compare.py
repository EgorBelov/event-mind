"""Reproduce the external audit from the local ledger, without model calls."""

import json
import statistics
import zipfile
from collections import Counter
from itertools import permutations
from typing import Any

from eval.audit.data import HOME, ROOT, save
from eval.transfer.semantic_io import DIR, cost
from eval.transfer.semantic_score import matches
from eval.transfer.teaching import folds

Row = dict[str, Any]


def edges() -> set[tuple[str, str]]:
    tree = json.loads((ROOT / "hierarchy.json").read_text())
    areas = json.loads((DIR / "curriculum.json").read_text())["areas"]
    return {
        (p, c)
        for p, values in [*tree.items(), *((a["area"], a["disciplines"]) for a in areas)]
        for c in values
        if c != p
    }


def prf(hit: float, gold: int, pred: int) -> Row:
    def ratio(x: float, y: int) -> float | None:
        return round(x / y, 4) if y else None

    return {
        "tp": hit,
        "fp": pred - hit,
        "fn": gold - hit,
        "p": ratio(hit, pred),
        "r": ratio(hit, gold),
        "f1": ratio(2 * hit, gold + pred),
    }


def evaluate(pairs: list[tuple[list[str], list[str]]], tree: set[tuple[str, str]]) -> Row:
    known = {x for e in tree for x in e}
    g = p = hit = half = covered = 0
    links = []
    for a, b in pairs:
        left, right = set(a), set(b)
        g += len(left)
        p += len(right)
        covered += len(left & known) + len(right & known)
        hit += len(left & right)
        missing, extra = sorted(left - right), sorted(right - left)
        relation = []
        for i, t in enumerate(missing):
            for j, u in enumerate(extra):
                if (t, u) in tree or (u, t) in tree:
                    relation.append({"left": i, "right": j})
                    links.append([t, u, "narrower" if (t, u) in tree else "broader"])
        half += matches(list(missing), list(extra), {"pairs": relation})
    return {
        "strict": prf(hit, g, p),
        "hierarchical": prf(hit + half / 2, g, p),
        "matched_edges": half,
        "possible_edges": links,
        "known": covered,
        "total": g + p,
    }


def cso() -> Row:
    with zipfile.ZipFile(HOME / "raw/gold.zip") as z:
        docs = list(json.loads(z.read("GoldStandard.json")).values())
    keys = ["relevant_rater_" + c for c in "ABC"]
    votes = [d["gold_standard"] for d in docs]
    return {
        "n": len(docs),
        "complete": sum(bool(d["title"] and d["abstract"]) for d in docs),
        "pair": evaluate([(v[a], v[b]) for v in votes for a, b in permutations(keys, 2)], set())[
            "strict"
        ],
        "majority_vs_rater": evaluate(
            [(v["majority_vote"], v[a]) for v in votes for a in keys], set()
        )["strict"],
        "machine": evaluate(
            [(d["gold_standard"]["majority_vote"], d["cso_output"]["final"]) for d in docs], set()
        )["strict"],
    }


def history() -> Row:
    result = {}
    for name in ["D2", "a0036", "a0058", "a0047"]:
        data = json.loads(
            (DIR / (("a0036" if name == "D2" else name) + "-development.json")).read_text()
        )
        stage = {"D2": "D2", "a0047": "eligibility"}.get(name, "final")
        runs = []
        for detail, original in zip(data["details"], data["metrics"], strict=True):
            pred = detail["pred"][stage]
            runs.append(
                {
                    **evaluate(
                        [
                            (
                                (["event"] if r["topics"] else [])
                                if stage == "eligibility"
                                else r["topics"],
                                pred[r["id"]],
                            )
                            for group in folds()
                            for r in group
                            if r["url"]
                        ],
                        edges(),
                    ),
                    "original": original[stage]["public"],
                }
            )
        result[name] = runs
    return result


def evidence(anchors: list[str], quotes: list[str], text: str) -> tuple[int, int, int]:
    links = [
        {"left": i, "right": j}
        for i, a in enumerate(anchors)
        for j, q in enumerate(quotes)
        if q and q in text and a.casefold() in q.casefold()
    ]
    return matches(list(anchors), list(quotes), {"pairs": links}), len(anchors), len(quotes)


def main() -> None:
    ref = json.loads((ROOT / "provisional.json").read_text())["rows"]
    source = {
        r["id"]: r["title"] + "\n" + r["text"]
        for r in json.loads((HOME / "pilot.json").read_text())
    }
    attempts = [json.loads(line) for line in (HOME / "calls.jsonl").read_text().splitlines()]
    calls = {r["key"]: r for r in attempts if "status" in r}
    rates = {
        r["key"]: r["multiplier"]
        for r in map(json.loads, (HOME / "requests.jsonl").read_text().splitlines())
    }
    if len(calls) * 2 != len(attempts) or rates.keys() != calls.keys():
        raise ValueError("incomplete")
    result: Row = {"cso": cso(), "legacy_public": history(), "calls": {}, "pilot": {}}
    for role in ["D2", "eligibility", "conditional", "dispatch", "student"]:
        group = [r for k, r in calls.items() if k.startswith(role + "/")]
        result["calls"][role] = {
            "n": len(group),
            "status": dict(Counter(r["status"] for r in group)),
            "tokens": [sum(r["tokens"][i] or 0 for r in group) for i in [0, 1]],
            "median": statistics.median(r["seconds"] for r in group),
            "upper_micro_cny": sum(cost(r, rates[r["key"]]) for r in group),
        }
    save(
        ROOT / "usage.json",
        [
            {
                **{field: r[field] for field in ("key", "seconds", "tokens", "status")},
                "upper_micro_cny": cost(r, rates[k]),
            }
            for k, r in sorted(calls.items())
        ],
    )
    predictions: Row = {}
    for name, role in [
        ("D2", "D2"),
        ("a0036", "conditional"),
        ("a0058", "student"),
        ("a0047", "dispatch"),
    ]:
        runs = []
        for n in range(2):
            batch = json.loads(
                (
                    HOME
                    / f'{"a0036" if name=="D2" else "a0058" if name=="a0047" else name}-{n}.json'
                ).read_text()
            )
            raw = {
                r["id"]: r["answer"] or {} for k, r in calls.items() if k.startswith(f"{role}/{n}/")
            }
            pred = batch["D2" if name == "D2" else "final"]
            gate = {k: bool(v) for k, v in batch["D2" if name == "D2" else "eligibility"].items()}
            if set(pred) != set(ref) or set(gate) != set(ref):
                raise ValueError("pilot")
            run: Row = {"gate": gate}
            if name != "a0047":
                run["topics"] = pred
            runs.append(run)
            for prefix in ["", "ru-", "devx-", "hay-"]:
                keys = [k for k in ref if k.startswith(prefix)]
                entry = (
                    result["pilot"].setdefault(prefix or "all", {}).setdefault(name, {"runs": []})
                )
                it = prf(
                    sum(ref[k]["it"] and gate[k] for k in keys),
                    sum(ref[k]["it"] for k in keys),
                    sum(gate[k] for k in keys),
                )
                stats: Row = {"it": it}
                if name != "a0047":
                    stats.update(evaluate([(ref[k]["topics"], pred[k]) for k in keys], edges()))
                    values = [
                        evidence(
                            ref[k]["anchors"], raw.get(k, {}).get("topic_evidence", []), source[k]
                        )
                        for k in keys
                    ]
                    stats["evidence"] = prf(*(sum(x[i] for x in values) for i in range(3)))
                entry["runs"].append(stats)
                if n:
                    entry["stability"] = {
                        field: round(
                            sum(
                                sorted(runs[0][field][k]) == sorted(run[field][k])
                                if field == "topics"
                                else runs[0][field][k] == run[field][k]
                                for k in keys
                            )
                            / len(keys),
                            4,
                        )
                        for field in run
                    }
        predictions[name] = runs
    save(ROOT / "predictions.json", predictions)
    save(ROOT / "comparison.json", result)


if __name__ == "__main__":
    main()
