"""Re-score the same model calls against separate, immutable annotations."""

import json
from hashlib import sha256

from eval.audit.annotate import fields, read, validate
from eval.audit.compare import Row, edges, evaluate, evidence, prf
from eval.audit.data import HOME, ROOT, digest, save
from eval.audit.pilot import EXPECTED

SHA = "bf4e7d73ea7e449afe47715784c2491caac22c8d8460e6afbc266dc724e27b11"


def inputs() -> list[Row]:
    data = (HOME / "pilot.json").read_text()
    if digest(data) != EXPECTED:
        raise ValueError("Pilot drift")
    return list(json.loads(data))


def references() -> Row:
    path = HOME / "first_cleaned.csv"
    if sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Annotation drift")
    human = read(path)
    validate(read(HOME / "first.csv"), human)
    rubric = json.loads((ROOT / "rubrics.json").read_text())
    result = {}
    for r in inputs():
        k = r["id"]
        title, text, flag, subjects, quotes, labels, _ = human[digest("blind1" + k)[:12]]
        if flag == "спорно" or (r["title"], r["text"]) != (title, text):
            raise ValueError(k)
        result[k] = {
            "it": flag == "да",
            "topics": [rubric[v] for v in fields(labels)],
            "anchors": fields(quotes),
            "subjects": fields(subjects),
        }
    return result


def score(ref: Row, runs: list[Row]) -> Row:
    if len(runs) != 2 or any(
        set(r[field]) != set(ref) for r in runs for field in ("gate", "topics")
    ):
        raise ValueError("Coverage")
    stats = []
    for r in runs:
        gate = r["gate"]
        tp = sum(v["it"] and gate[k] for k, v in ref.items())
        it = prf(tp, sum(v["it"] for v in ref.values()), sum(gate.values()))
        stats.append(
            {**evaluate([(v["topics"], r["topics"][k]) for k, v in ref.items()], edges()), "it": it}
        )
    a, b = runs
    return {
        "runs": stats,
        "stability": round(
            sum(set(a["topics"][k]) == set(b["topics"][k]) for k in ref) / len(ref), 4
        ),
        "gate_stability": round(sum(a["gate"][k] == b["gate"][k] for k in ref) / len(ref), 4),
    }


def main() -> None:
    human = references()
    old = json.loads((ROOT / "provisional.json").read_text())["rows"]
    predictions = json.loads((ROOT / "predictions.json").read_text())
    calls = {
        tuple(c["key"].split("/")[:3]): c["answer"]
        for c in map(json.loads, (HOME / "calls.jsonl").read_text().splitlines())
        if "status" in c
    }
    result: Row = {
        "reviewers": 1,
        "sha256": SHA,
        "labels": {k: {"topics": r["topics"], "it": r["it"]} for k, r in human.items()},
        "agreement": evaluate([(r["topics"], old[k]["topics"]) for k, r in human.items()], edges()),
    }
    source = {r["id"]: r["title"] + "\n" + r["text"] for r in inputs()}
    for name, role in [("D2", "D2"), ("a0036", "conditional"), ("a0058", "student")]:
        for label, ref in [("assistant", old), ("reviewer", human)]:
            result.setdefault(label, {})[name] = stats = score(ref, predictions[name])
            for n, entry in enumerate(stats["runs"]):
                counts = [
                    evidence(
                        ref[k]["anchors"],
                        calls.get((role, str(n), k), {}).get("topic_evidence", []),
                        source[k],
                    )
                    for k in ref
                ]
                entry["evidence"] = prf(*(sum(x[i] for x in counts) for i in range(3)))
                if label == "assistant":
                    baseline = json.loads((ROOT / "comparison.json").read_text())["pilot"]["all"][
                        name
                    ]["runs"][n]
                    if baseline != entry:
                        raise ValueError("Baseline mismatch")
    save(ROOT / "human_scores.json", result)
    save(HOME / "review-subjects.json", human)


if __name__ == "__main__":
    main()
