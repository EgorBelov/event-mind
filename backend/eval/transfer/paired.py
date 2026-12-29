"""Описательный парный бутстрэп по анонсам, оба повтора сохраняются вместе."""

import numpy as np

from eval.transfer.iterate import save
from eval.transfer.live import ROOT, Row, cases
from eval.transfer.semantic_io import DIR
from eval.transfer.semantic_loop import load


def paired(rows: list[Row], report: Row) -> Row:
    public = [r for r in rows if r["url"]]
    n = len(public)
    ids = np.random.default_rng(42).integers(n, size=(10000, n))
    samples = {}
    for stage in ("D2", "final"):
        scores = []
        for m in report["metrics"]:
            e = m[stage]["errors"]
            counts = np.array(
                [
                    [e[r["id"]][k] for k in ("tp", "fp", "fn")]
                    if r["id"] in e
                    else [len(r["topics"]), 0, 0]
                    for r in public
                ]
            )
            assert counts.sum(axis=0).tolist() == [
                m[stage]["public"][k] for k in ("tp", "fp", "fn")
            ]
            tp, fp, fn = counts[ids].sum(axis=1).T
            scores.append(2 * tp / np.maximum(1, 2 * tp + fp + fn))
        samples[stage] = np.minimum(*scores)
    gain = samples["final"] - samples["D2"]
    return {
        "size": n,
        "resamples": len(ids),
        "seed": 42,
        "worst_gain_95": np.quantile(gain, [0.025, 0.975]).tolist(),
        "fraction_at_least_three_points": float(np.mean(gain >= 0.03)),
    }


if __name__ == "__main__":
    wide = load(ROOT / "external.json") + cases("transfer")
    dev = wide + cases("independent") + cases("dev")
    results = {}
    for p in sorted(DIR.glob("*-development.json")):
        name = p.name.split("-")[0]
        results[name] = {"development": paired(dev, load(p))}
        initial = load(DIR / f"{name}-wide.json")
        if len(initial["metrics"]) == 2:
            results[name]["wide"] = paired(wide, initial)
    save(DIR / "paired.json", results)
