"""Descriptive paired resampling by announcement. Both repeats stay together."""

import random

from eval.audit.data import save
from eval.layers.sample import ROOT
from eval.layers.score import load, metric, primary
from eval.transfer.live import Row


def contrast(keys: list[str], ref: Row, first: list[Row], second: list[Row], field: str) -> Row:
    def counts(output: list[Row]) -> list[list[tuple[int, int]]]:
        return [
            [
                (int(m["tp"]), int(2 * m["tp"] + m["fp"] + m["fn"]))
                for k in keys
                for m in [metric([k], ref, one, field)]
            ]
            for one in output
        ]

    a, b = counts(first), counts(second)

    def diff(idx: list[int]) -> float | None:
        vals = []
        for group in [a, b]:
            fs = []
            for run in group:
                den = sum(run[i][1] for i in idx)
                if not den:
                    return None
                fs.append(2 * sum(run[i][0] for i in idx) / den)
            vals.append(min(fs))
        return 100 * (vals[1] - vals[0])

    rng = random.Random(3107)
    values = sorted(
        v
        for _ in range(5000)
        if (v := diff(rng.choices(range(len(keys)), k=len(keys)))) is not None
    )
    return {
        "delta_pp": round(diff(list(range(len(keys)))) or 0, 2),
        "n": len(values),
        "interval": [round(values[int(q * (len(values) - 1))], 2) for q in [0.025, 0.975]],
    }


def main() -> None:
    out = load("outputs.json")
    keys = [k for k, v in load("manifest.json").items() if v["source"] != "synthetic"]
    comparisons = [
        ("flash_d2", "flash_layers"),
        ("pro_d2", "pro_layers"),
        ("flash_layers", "pro_layers"),
        ("flash_d2", "pro_d2"),
    ]
    save(
        ROOT / "paired.json",
        {
            name: {
                a + " to " + b: {
                    field: contrast(keys, ref, out[a], out[b], field)
                    for field in (
                        ["it", "root", "subject"]
                        if a.endswith("layers") and b.endswith("layers")
                        else ["it", "root"]
                    )
                }
                for a, b in comparisons
            }
            for name, ref in [("primary", primary()), ("second", load("review.json"))]
        },
    )


if __name__ == "__main__":
    main()
