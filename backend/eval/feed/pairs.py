"""Frozen local pair scorer. No reference labels or external inference."""

import asyncio
import json
import os
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from eval.feed.collect import ROOT, Meter, inputs, profiles
from eval.feed.extract import extract

REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
FILES = {
    "model.onnx": "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
    "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
}


class PairModel:
    def __init__(self, root: Path, *, files: dict[str, str] = FILES):
        for name, digest in files.items():
            with (root / name).open("rb") as stream:
                actual = file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(name)
        import onnxruntime as rt  # type: ignore[import-not-found]
        import tokenizers  # type: ignore[import-not-found]

        opts = rt.SessionOptions()
        opts.intra_op_num_threads = 2
        self.model = rt.InferenceSession(
            str(root / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.names = {x.name for x in self.model.get_inputs()}
        self.tokenizer = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512, strategy="only_second")

    def score(self, goal: str, text: str) -> tuple[float, bool]:
        seq = self.tokenizer.encode(goal, text)
        fields = {
            "input_ids": seq.ids,
            "attention_mask": seq.attention_mask,
            "token_type_ids": seq.type_ids,
        }
        tensors = {k: np.asarray([fields[k]], dtype=np.int64) for k in self.names}
        out = self.model.run(None, tensors)[0]
        if out.size != 1 or not np.isfinite(out).all():
            raise ValueError("Invalid pair output")
        return float(out.item()), bool(seq.overflowing)


async def run() -> None:
    meter = Meter(False)
    cards = inputs()
    proposals = [await extract(meter, i, c) for i, c in enumerate(cards)]
    model = PairModel(Path(os.environ["H3_MODEL"]))
    report: dict[str, Any] = {
        "revision": REVISION,
        "hashes": [sha256(json.dumps(c).encode()).hexdigest() for c in cards],
        "goals": [sha256(g.encode()).hexdigest() for g, _ in profiles],
    }
    for mode in ("H3", "original"):
        report[mode] = []
        for j, (goal, _) in enumerate(profiles):
            start = perf_counter()
            scores = []
            truncated = []
            for i, (card, proposal) in enumerate(zip(cards, proposals, strict=True)):
                subjects = [x["subject"] for x in proposal["subjects"]] if mode == "H3" else []
                text = "\n".join([card["title"], *subjects, card["text"]])
                value, cut = model.score(goal, text)
                scores.append(value)
                if cut:
                    truncated.append(i)
            ms = round((perf_counter() - start) * 1000, 2)
            report[mode].append({"scores": scores, "ms": ms, "truncated": truncated})
            print(mode, j, ms, flush=True)
    (ROOT / "pairs.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(run())
