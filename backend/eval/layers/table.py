"""Recompute published measurements without calls, private logs, or source texts."""

from eval.layers.sample import ROOT
from eval.layers.score import compare, load, primary

NAMES = {
    "flash_d2": "Flash D2",
    "flash_layers": "Flash, разделение",
    "pro_d2": "Pro D2",
    "pro_layers": "Pro, разделение",
}
TASKS = {"it": "ИТ-программа", "subject": "Предмет", "root": "Направление", "leaf": "Подраздел"}


def table() -> str:
    report, output, manifest = load("report.json"), load("outputs.json"), load("manifest.json")
    lines = [
        "# Q2I. Парные прогоны",
        "",
        "В каждой ячейке точность, полнота и F1 в процентах. "
        "Для D2 предмет измерен косвенно по цитате. Устойчивость дана в процентах.",
        "",
    ]
    for group, title in [("real", "Реальные"), ("synthetic", "Синтетические"), ("all", "Вместе")]:
        keys = [
            k
            for k, d in manifest.items()
            if group == "all" or (d["source"] == "synthetic") == (group == "synthetic")
        ]
        for refname, ref in [("primary", primary()), ("second", load("review.json"))]:
            lines.extend(
                [
                    f"## {title}, {len(keys)} карточек, разметка "
                    + ("Codex" if refname == "primary" else "Flash"),
                    "",
                    "| Вариант | Задача | Первый прогон | Второй прогон | Устойчивость |",
                    "|---|---|---|---|---|",
                ]
            )
            for arm, label in NAMES.items():
                expected = report[arm][group][refname]
                actual = compare(keys, ref, output[arm], list(expected))
                if actual != expected:
                    raise ValueError((arm, group, refname))
                for f, stats in actual.items():
                    values = [
                        " / ".join(
                            f"{r[k]*100:.1f}" if r[k] is not None else "—" for k in ["p", "r", "f1"]
                        )
                        for r in stats["runs"]
                    ]
                    lines.append(
                        f"| {label} | {TASKS[f]} | {values[0]} | {values[1]} | "
                        f"{stats['stable']*100:.1f} |"
                    )
            lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    (ROOT / "results.md").write_text(table())
