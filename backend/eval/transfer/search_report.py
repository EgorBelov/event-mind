"""Офлайн-сводка расхода, раннего отсева и устойчивости. Никаких запросов."""

import csv
import json
import sys
from collections import defaultdict

from eval.topics.accept import METRICS
from eval.transfer.diagnostics import cost, interval
from eval.transfer.live import Row, cases
from eval.transfer.optimizer import GROUPS
from eval.transfer.search_io import HOME, ceiling, reserved


def report() -> Row:
    state = json.loads((HOME / "state.json").read_text())
    rows = cases("transfer") + cases("independent")
    events = [json.loads(line) for line in (HOME / "calls.jsonl").read_text().splitlines()]
    calls = [r for r in events if "status" in r]
    groups: dict[str, list[Row]] = defaultdict(list)
    for r in calls:
        groups[r["key"].split("/")[0]].append(r)
    history = [json.loads(line) for line in (HOME / "cost.jsonl").read_text().splitlines()]
    spent = history[-1]
    summary: Row = {
        "leader": state["leader"],
        "cost": cost(calls),
        "pending": len(events) - 2 * len(calls),
        "peak_estimate_cny": ceiling(calls),
        "reserved_with_debits": reserved(history, calls),
        "roles": {k: sum(r["id"] == k for r in calls) for k in ("editor", "diagnosis")},
        "versions_screened": len(list(HOME.glob("*-metrics.json"))) - 1,
        "latest_balance_check": spent,
        "versions": {},
    }
    for name in dict.fromkeys(["D2", *groups]):
        item: Row = {}
        if name in groups:
            item["usage_with_editor"] = cost(groups[name])
        path = HOME / f"{name}-metrics.json"
        if path.exists():
            result = json.loads(path.read_text())
            item["screening"] = {
                k: result["checks"][k] for k in ("tokens", "attempts", "failures", "median", "p95")
            }
            item["metrics"] = {g: {m: result[g][m] for m in METRICS} for g in GROUPS}
            item["false_events"] = result["checks"]["false_events"]
            item["error_counts"] = [result["all"][k] for k in ("fp", "fn")]
        summary["versions"][name] = item
    from eval.transfer.optimizer import control
    from eval.transfer.repeat import details
    from eval.transfer.search_io import flatten

    baseline = details(rows, [control("transfer", i) + control("independent", i) for i in [0, 1]])
    for name in summary["versions"]:
        if name == "D2":
            pair = {name: baseline}
        else:
            index = {a["key"]: a for a in groups[name]}
            try:
                passes = [[flatten(index[f"{name}/{i}/{r['id']}"]) for r in rows] for i in [0, 1]]
            except KeyError:
                continue
            pair = {"D2": baseline, name: details(rows, passes)}
        summary["versions"][name]["stability"] = pair[name]["stability"]
        summary["versions"][name]["repeat_public"] = {
            m: pair[name]["all"][1]["public"][m] for m in METRICS
        }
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
    summary["external"] = json.loads((HOME / "external-report.json").read_text())
    from eval.transfer.confirm import stability

    trial_rows = json.loads((HOME / "external-inputs.json").read_text())["rows"]
    baseline_index = {a["key"]: a for a in groups["D2"]}
    summary["external"]["control_stability"] = stability(
        trial_rows, [[baseline_index[f"D2/{i}/{r['id']}"] for r in trial_rows] for i in [0, 1]]
    )
    return summary


def table(data: Row) -> None:
    writer = csv.writer(sys.stdout, delimiter=";", lineterminator="\n")
    writer.writerow(
        [
            "Версия",
            "Сравнение с",
            "Точность",
            "Полнота",
            "F1",
            "Реальные, точность",
            "Реальные, полнота",
            "Реальные, F1",
            "Вымышленные, точность",
            "Вымышленные, полнота",
            "Вымышленные, F1",
            "Реальные, точность повторно",
            "Реальные, полнота повторно",
            "Реальные, F1 повторно",
            "Реальные, устойчивость",
            "Лишние темы",
            "Пропущенные темы",
            "Ложные включения",
            "Ошибки первого прохода",
            "Медиана, с",
            "95-й процентиль, с",
            "Все новые вызовы",
            "Токены входа",
            "Токены выхода",
            "Состояние",
        ]
    )
    state = json.loads((HOME / "state.json").read_text())
    steps = {v["name"]: v for v in state["history"]}
    for name, item in data["versions"].items():
        step = steps.get(name, {})
        usage = item.get("usage_with_editor", {})
        group = item.get("metrics", {})
        checks = item.get("screening", {})
        status = (
            "контроль"
            if name == "D2"
            else "отклонён"
            if step.get("reject")
            else "пропущен до измерения"
            if step.get("decision")
            else "промежуточный лидер"
            if step
            else "прерван"
        )
        values = [group.get(g, {}).get(m, "") for g in GROUPS for m in METRICS]
        row = [
            name,
            step.get("parent", ""),
            *values,
            *[item.get("repeat_public", {}).get(m, "") for m in METRICS],
            item.get("stability", {}).get("public", ""),
            *item.get("error_counts", ["", ""]),
            len(item.get("false_events", [])) if checks else "",
            checks.get("failures", ""),
            checks.get("median", ""),
            checks.get("p95", ""),
            usage.get("attempts", 0),
            *usage.get("tokens", [0, 0]),
            status,
        ]
        writer.writerow(
            [str(round(v, 4)).replace(".", ",") if isinstance(v, float) else v for v in row]
        )

    for label, version in [("D2", "D2"), ("candidate", "v0066")]:
        a, b = (part[label] for part in data["external"]["metrics"])
        values = [a[g][m] for g in GROUPS for m in METRICS]
        row = [
            version + " (внешняя)",
            "D2" if label != "D2" else "",
            *values,
            *[b["public"][m] for m in METRICS],
            data["external"]["stability" if label != "D2" else "control_stability"]["public"],
            a["all"]["fp"],
            a["all"]["fn"],
            len(a["checks"]["false_events"]),
            a["checks"]["failures"],
            a["checks"]["median"],
            a["checks"]["p95"],
            "",
            "",
            "",
            "входит в расход версии",
        ]
        writer.writerow(
            [str(round(v, 4)).replace(".", ",") if isinstance(v, float) else v for v in row]
        )


if __name__ == "__main__":
    if "--csv" in sys.argv:
        table(report())
    else:
        print(json.dumps(report(), ensure_ascii=False, indent=2))
