"""Автономная проверка отсутствующих тем. Никаких изменений рабочего подбора."""

import asyncio
import json
import os
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from eval.feed.absence_labels import LABELS, QUESTIONS
from eval.feed.collect import ROOT, inputs, profiles
from eval.feed.request_check import Encoder, Row, grade, intent, scheduled, search, summary
from eval.feed.request_labels import ANSWERS
from eventmind.domain.events.entities import Event

FILES = {
    "model.onnx": "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
    "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
}


class Classifier:
    def __init__(self) -> None:
        import onnxruntime as rt  # type: ignore[import-not-found]
        import tokenizers  # type: ignore[import-not-found]

        root = Path(os.environ["Q2I_ENCODER"]) / "pair"
        for name, digest in FILES.items():
            assert sha256((root / name).read_bytes()).hexdigest() == digest
        self.tokenizer = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512, strategy="only_second")
        options = rt.SessionOptions()
        options.intra_op_num_threads = 2
        self.model = rt.InferenceSession(
            str(root / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def score(self, phrase: str, event: Event) -> float:
        tokens = self.tokenizer.encode(phrase, f"{event.title}\n{event.description}")
        args = {
            "input_ids": np.array([tokens.ids], dtype=np.int64),
            "attention_mask": np.array([tokens.attention_mask], dtype=np.int64),
        }
        return float(self.model.run(["logits"], args)[0][0, 0])


def assess(ids: list[int], labels: list[int]) -> Row:
    row = grade(ids, labels, set())
    row["available_hits"] = sum(labels[j] >= 2 for j in ids)
    row["extra"] = sum(g < 2 for g in row["grades"])
    return row


def totals(rows: list[Row]) -> Row:
    rare = [r for r in rows if 0 < r["n"] < 5]
    return dict(
        summary(rows),
        extra=sum(r["extra"] for r in rows),
        rare_hits=sum(sum(g >= 2 for g in r["grades"]) for r in rare),
        rare_available=sum(r["available_hits"] for r in rare),
        rare_total=sum(r["n"] for r in rare),
        max_recall=mean(r["available_hits"] / r["n"] for r in rare) if rare else None,
    )


def compare(ids: list[int], scores: dict[int, float], labels: list[int]) -> Row:
    assert len(set(ids)) == len(ids)
    kept = [i for i in ids if scores[i] > 0]
    return {"ids": ids, "control": assess(ids, labels), "filtered": assess(kept, labels)}


async def main() -> None:
    data = inputs()
    encoder = Encoder()
    events = await scheduled(encoder, data)
    model = Classifier()
    new = json.loads(LABELS.read_text())
    original = json.loads((ROOT / "request_after.json").read_text())
    for name, refs, answers in (
        ("new", new["votes"], new["filters"]),
        (
            "original",
            json.loads((ROOT / "machine.json").read_text()),
            json.loads(ANSWERS.read_text())[: len(profiles)],
        ),
    ):
        phrases = QUESTIONS if name == "new" else [p[0] for p in profiles]
        assert [x["phrase"] for x in answers] == phrases
        assert [r["hash"] for r in refs] == [
            sha256(json.dumps(c).encode()).hexdigest() for c in data
        ]
        arms = {"search": await search(events, encoder, refs, filters=answers)}
        for mode in ("cold", "profile"):
            arms[mode] = await intent(events, encoder, refs, mode, phrases=phrases)
        if name == "original":
            for key, rows in arms.items():
                assert [r["top"] for r in rows] == [r["top"] for r in original[key][: len(rows)]]
        report: list[Row] = []
        for i, phrase in enumerate(phrases):
            sets: dict[str, list[int]] = {
                k: v[i]["top" if k == "search" else "ids"] for k, v in arms.items()
            }
            pool = sorted({idx for ids in sets.values() for idx in ids})
            start = perf_counter()
            scores = {idx: model.score(phrase, events[idx]) for idx in pool}
            elapsed = round((perf_counter() - start) * 1000, 2)
            labels = [r["labels"][i] for r in refs]
            report.append(
                {
                    "scores": scores,
                    "ms": elapsed,
                    "arms": {k: compare(ids, scores, labels) for k, ids in sets.items()},
                }
            )
        for k in arms:
            for variant in ("control", "filtered"):
                print(name, k, variant, totals([r["arms"][k][variant] for r in report]), flush=True)
        (ROOT / f"absence_{name}.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
