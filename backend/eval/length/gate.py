"""Post-hoc decision to abstain. No inference and no new fitting."""

import json
from statistics import median

from eval.audit.data import save
from eval.feed.collect import ROOT as OLD
from eval.feed.compare import metrics
from eval.fusion.sample import ROOT as NEW
from eval.length.report import OTHER, Row, report
from eval.length.run import ROOT


def gate(scores: list[float], cutoff: float) -> tuple[bool, int]:
    for j, value in enumerate(scores, 1):
        if value >= cutoff:
            return True, j
    return False, len(scores)


def experiment() -> Row:
    base = report()["median"]
    scores = json.loads((ROOT / "scores.json").read_text())
    output: Row = {}
    for name in OTHER:
        refs = json.loads(((OLD if name == "older" else NEW) / "machine.json").read_text())
        controls = json.loads(
            (NEW / ("older.json" if name == "older" else "rankings.json")).read_text()
        )
        if name == "older":
            controls = controls["rankings"]
        group = base[name]
        rows = []
        for j, (control, values) in enumerate(zip(controls, scores[name]["rows"], strict=True)):
            ids = control["retrieval"]["20"]["merged"]
            top = control["results"]["fusion"]
            by_id = dict(zip(ids, values, strict=True))
            order = top + [i for i in ids if i not in top]
            allowed, used = gate([by_id[i]["logit"] for i in order], group["cutoff"])
            labels = [r["labels"][j] for r in refs]
            score = metrics(top if allowed else [], labels)
            score["checked"] = used
            score["estimated_ms"] = sum(by_id[i]["ms"] for i in order[:used])
            score["in_top"] = allowed and used <= len(top)
            if score["n"]:
                remaining = [by_id[i]["logit"] for i in order if labels[i] < 2]
                score["negative_pool"] = len(remaining)
                score["stress_false_accept"] = gate(remaining, group["cutoff"])[0]
            rows.append(score)
        output[name] = {
            "full_hits": sum(g >= 2 for i in group["full"] for g in rows[i]["grades"]),
            "full_slots": len(group["full"]) * 5,
            "few_hits": sum(g >= 2 for i in group["few"] for g in rows[i]["grades"]),
            "few_extra": sum(g < 2 for i in group["few"] for g in rows[i]["grades"]),
            "empty_false": sum(bool(rows[i]["top"]) for i in group["empty"]),
            "no_support_in_top": sum(bool(r["top"]) and not r["in_top"] for r in rows),
            "false_stress": sum(r.get("stress_false_accept", False) for r in rows),
            "stress_total": sum(bool(r["n"]) for r in rows),
            "estimated_ms": median(r["estimated_ms"] for r in rows),
            "profiles": rows,
        }
    return output


if __name__ == "__main__":
    data = experiment()
    save(ROOT / "gate.json", data)
    for k, v in data.items():
        print(k, {key: value for key, value in v.items() if key != "profiles"})
