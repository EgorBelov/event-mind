"""Полная стоимость серии и проверка порога до повторов. Только чтение."""

import json

from eval.transfer.iterate import HOME, SPLITS, measure, rank
from eval.transfer.live import Row, cases


def report() -> Row:
    totals = [0, 0]
    n = 0
    variants: Row = {}
    for path in sorted(HOME.rglob("*.json")):
        data = json.loads(path.read_text())
        runs = list(data.get("runs", {}).values())
        for a in runs:
            n += 1
            for i, t in enumerate(a["tokens"]):
                totals[i] += t or 0
        if "metrics" not in data:
            continue
        groups = {}
        for s in SPLITS:
            rows = [r for r in cases(s) if r["id"] in data["inputs"]]
            ids = {r["id"] for r in rows}
            groups[s] = measure(rows, [a for a in runs if a["id"] in ids])
        groups["combined"] = data["metrics"]
        variants[path.stem] = {
            "minimum": rank(data["metrics"])[0],
            "groups": groups,
        }
    return {"saved": n, "tokens": totals, "variants": variants}


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=2))
