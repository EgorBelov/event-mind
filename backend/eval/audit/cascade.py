"""Diagnostic fallback for empty semantic predictions, never used for publication."""

import json

from eval.audit.data import ROOT, save
from eval.audit.facets import WORK, controls, data, decode, payloads
from eval.audit.human import references, score
from eval.transfer.live import Row, SupportedEvent
from eval.transfer.semantic_io import cost, request_lines
from eval.transfer.semantic_report import ledger
from eventmind.application.ingestion.normalizer import postprocess


def main() -> None:
    stats = ledger(WORK)
    if stats["pending"]:
        raise ValueError("incomplete")
    rates = {r["key"]: r["multiplier"] for r in map(json.loads, request_lines(WORK))}
    records = [
        c for c in map(json.loads, (WORK / "calls.jsonl").read_text().splitlines()) if "status" in c
    ]
    save(
        ROOT / "facets_usage.json",
        [
            {
                **{k: c[k] for k in ["key", "seconds", "tokens", "status"]},
                "upper_micro_cny": cost(c, rates[c["key"]]),
            }
            for c in records
        ],
    )
    calls = {tuple(c["key"].split("/")[:3]): c["answer"] or {} for c in records}
    result: Row = {}
    for transfer in (False, True):
        rows = data(transfer)
        base = controls(transfer)
        for group in ["real", "synthetic"] if transfer else ["pilot"]:
            ref = (
                references()
                if not transfer
                else {
                    r["id"]: {"topics": r["topics"], "it": bool(r["topics"])}
                    for r in rows
                    if bool(r["url"]) == (group == "real")
                }
            )
            series: Row = {"D2": [], "summary": [], "fallback": [], "confirmed": []}
            for n in ("0", "1"):
                payload = payloads("summary", rows, n, base)
                d2 = {
                    k: postprocess(SupportedEvent.model_validate(base[n, k])).semantic_topics
                    if base[n, k]
                    else []
                    for k in ref
                }
                alternate = {k: decode(calls["summary", n, k], payload[k]) for k in ref}
                combined = {k: d2[k] or alternate[k] for k in ref}
                confirmed = {k: [t for t in d2[k] if t in alternate[k]] for k in ref}
                for name, pred in [
                    ("confirmed", confirmed),
                    ("D2", d2),
                    ("summary", alternate),
                    ("fallback", combined),
                ]:
                    series[name].append(
                        {"topics": pred, "gate": {k: bool(v) for k, v in pred.items()}}
                    )
            result[group] = {name: score(ref, runs) for name, runs in series.items()}
            result[group]["recovered"] = [
                {k: v for k, v in r["topics"].items() if v and not d["topics"][k]}
                for r, d in zip(series["fallback"], series["D2"], strict=True)
            ]
    save(ROOT / "cascade.json", result)


if __name__ == "__main__":
    main()
