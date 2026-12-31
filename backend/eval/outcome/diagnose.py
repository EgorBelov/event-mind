"""Post-hoc attribution. Never choose a decision threshold from this report."""

import json
from statistics import mean

from eval.audit.data import save
from eval.feed.collect import ROOT as OLD
from eval.feed.compare import metrics
from eval.fusion.sample import ROOT as NEW
from eval.outcome.collect import ROOT, TASKS
from eval.outcome.report import METHODS, Row, grades, read


def diagnose() -> Row:
    pools = read("pools")
    scores = read("scores")
    base = read("report")["median"]
    data: Row = {}
    for name in TASKS:
        root = OLD if name == "older" else NEW
        data[name] = {}
        extra = grades(read(name), None)
        prior = grades(json.loads((root / "machine.json").read_text()), None)
        for group, labels, start in [("historic", prior, 0), ("fresh", extra, len(prior))]:
            out: Row = {}
            for mode in METHODS:
                rows = []
                for j, y in enumerate(labels):
                    ids = pools[name]["rows"][j + start]["ids"]
                    values = scores[name]["scores"][j + start][mode]
                    pairs = [(i, x) for i, x in zip(ids, values, strict=True) if x is not None]
                    ranked = sorted(pairs, key=lambda p: -p[1])
                    order = metrics([i for i, _ in ranked[:5]], y)
                    retained = base[name][group]["rows"][j][mode]
                    pos = [x for i, x in pairs if y[i] >= 2]
                    neg = [x for i, x in pairs if y[i] < 2]
                    order["best_positive"] = max(pos, default=None)
                    order["best_negative"] = max(neg, default=None)
                    order["available"] = sum(y[i] >= 2 for i in ids)
                    order["represented"] = len(pos)
                    order["above_cut"] = sum(
                        x >= base[name]["thresholds"][mode]["cut"] for x in pos
                    )
                    order["shown"] = sum(g >= 2 for g in retained["grades"])
                    rows.append(order)
                full = [r for r in rows if r["n"] >= 5]
                counts = [
                    sum(min(5, r[k]) for r in full)
                    for k in ("available", "represented", "above_cut", "shown")
                ]
                out[mode] = {
                    "profiles": rows,
                    "useful_slots": [len(full) * 5, *counts],
                    "order_precision": mean(r["precision"] for r in full) if full else None,
                }
            data[name][group] = out
    return data


if __name__ == "__main__":
    data = diagnose()
    save(ROOT / "diagnosis.json", data)
    for name, groups in data.items():
        for group, values in groups.items():
            for mode, v in values.items():
                print(name, group, mode, v["order_precision"], v["useful_slots"])
                if mode == "H9":
                    print(
                        [
                            (
                                x["n"],
                                round(x["best_positive"] or 0, 3),
                                round(x["best_negative"] or 0, 3),
                            )
                            for x in v["profiles"]
                        ]
                    )
