"""Post-hoc diagnostic of shortlist coverage, never a deployable ranking score."""

import json
from typing import Any

from eval.feed.collect import ROOT


def coverage(report: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for ref in ("median", "first", "second"):
        arms = report[ref]
        rows = []
        for i in arms["current"]["full"]:
            useful = []
            for arm in ("current", "H1", "H3_order"):
                row = arms[arm]["profiles"][i]
                useful.append({j for j, g in zip(row["top"], row["grades"], strict=True) if g >= 2})
            current, hybrid, pair = useful
            rows.append(
                {
                    "profile": i,
                    "current": len(current),
                    "h1": len(hybrid),
                    "union": len(current | hybrid),
                    "h3_extra": len(pair - current - hybrid),
                }
            )
        out[ref] = {
            "profiles": rows,
            "ceiling_hits": sum(min(5, r["union"]) for r in rows),
            "slots": 5 * len(rows),
        }
    return out


if __name__ == "__main__":
    data = coverage(json.loads((ROOT / "pair_report.json").read_text()))
    print(json.dumps(data["median"]))
    (ROOT / "coverage.json").write_text(json.dumps(data, indent=2) + "\n")
