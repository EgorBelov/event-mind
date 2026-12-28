"""Офлайн-сводка расхода, раннего отсева и устойчивости. Никаких запросов."""

import json
from collections import defaultdict

from eval.topics.accept import METRICS
from eval.transfer.diagnostics import cost, interval
from eval.transfer.live import Row, cases
from eval.transfer.optimizer import GROUPS
from eval.transfer.search_io import HOME, ceiling


def report() -> Row:
    state = json.loads((HOME / "state.json").read_text())
    rows = cases("transfer") + cases("independent")
    events = [json.loads(line) for line in (HOME / "calls.jsonl").read_text().splitlines()]
    calls = [r for r in events if "status" in r]
    groups: dict[str, list[Row]] = defaultdict(list)
    for r in calls:
        groups[r["key"].split("/")[0]].append(r)
    spent = json.loads((HOME / "cost.jsonl").read_text().splitlines()[-1])
    summary: Row = {
        "leader": state["leader"],
        "cost": cost(calls),
        "pending": len(events) - 2 * len(calls),
        "peak_estimate_cny": ceiling(calls),
        "latest_balance_check": spent,
        "versions": {},
    }
    for name in ["D2", *groups]:
        item: Row = {}
        if name != "D2":
            item["usage_with_editor"] = cost(groups[name])
        path = HOME / f"{name}-metrics.json"
        if path.exists():
            result = json.loads(path.read_text())
            item["metrics"] = {g: {m: result[g][m] for m in METRICS} for g in GROUPS}
            item["false_events"] = result["checks"]["false_events"]
            item["error_counts"] = [result["all"][k] for k in ("fp", "fn")]
        summary["versions"][name] = item
    for path in HOME.glob("*-repeat.json"):
        name = path.stem.removesuffix("-repeat")
        pair = json.loads(path.read_text())
        summary["versions"][name]["delta_f1_95"] = {
            g: [
                interval(
                    [r for r in rows if g == "all" or bool(r["url"]) == (g == "public")],
                    before[g],
                    after[g],
                )
                for before, after in zip(pair["D2"]["all"], pair[name]["all"], strict=True)
            ]
            for g in GROUPS
        }
    return summary


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=2))
