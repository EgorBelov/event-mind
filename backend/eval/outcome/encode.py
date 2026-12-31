"""Offline goal similarity. This module never reads labels or contacts the model API."""

import asyncio
import json
import os
from hashlib import file_digest
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from eval.audit.data import digest, save
from eval.feed import collect as old
from eval.feed.extract import extract
from eval.fusion import sample as new
from eval.outcome.collect import HOME, ROOT, TASKS, cards, grounded, infer
from eval.outcome.pools import tasks

FILES = {
    "model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}
Vector = NDArray[np.float32]


class E5:
    def __init__(self, path: Path) -> None:
        for name, value in FILES.items():
            with (path / name).open("rb") as f:
                if file_digest(f, "sha256").hexdigest() != value:
                    raise ValueError(name)
        import onnxruntime as rt  # type: ignore[import-not-found]
        import tokenizers  # type: ignore[import-not-found]

        options = rt.SessionOptions()
        options.intra_op_num_threads = 2
        self.model = rt.InferenceSession(
            str(path / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = tokenizers.Tokenizer.from_file(str(path / "tokenizer.json"))
        self.names = {x.name for x in self.model.get_inputs()}

    def vector(self, text: str) -> Vector:
        seq = self.tokenizer.encode("query: " + text)
        if len(seq.ids) > 512:
            raise ValueError("Input too long")
        fields = {
            "input_ids": seq.ids,
            "attention_mask": seq.attention_mask,
            "token_type_ids": seq.type_ids,
        }
        output = self.model.run(
            None, {k: np.asarray([fields[k]], dtype=np.int64) for k in self.names}
        )[0]
        if output.shape != (1, len(seq.ids), 384):
            raise ValueError(output.shape)
        v = np.asarray(output[0].mean(axis=0), dtype=np.float32)
        if not np.isfinite(v).all() or not v.any():
            raise ValueError("Invalid vector")
        return np.asarray(v / np.linalg.norm(v), dtype=np.float32)


async def run() -> None:
    pools = json.loads((ROOT / "pools.json").read_text())
    encoder = E5(Path(os.environ["H9_ENCODER"]))
    meter = old.Meter(False, directory=HOME)
    output: dict[str, Any] = {}
    for name in TASKS:
        prior = old.Meter(False, directory=old.DIR if name == "older" else new.HOME)
        rows = cards(name)
        assert pools[name]["hashes"] == [digest(json.dumps(c)) for c in rows]
        texts: dict[str, list[list[str]]] = {"subjects": [], "H9": []}
        total = verified = 0
        for i, row in enumerate(rows):
            analysis = await extract(prior, i, row)
            goals = await infer(meter, row)
            total += len(goals.goals)
            verified += sum(bool(grounded(row, type(goals)(goals=[g]))) for g in goals.goals)
            texts["subjects"].append([s["subject"] for s in analysis["subjects"]])
            texts["H9"].append(grounded(row, goals))
        group: dict[str, Any] = {"proposed": total, "verified": verified}
        start = perf_counter()
        vectors = {
            k: [[encoder.vector(t) for t in doc] for doc in docs] for k, docs in texts.items()
        }
        group["prepare_s"] = round(perf_counter() - start, 3)
        group["counts"] = {k: [len(doc) for doc in docs] for k, docs in texts.items()}
        timings = []
        scores = []
        for task, pool in zip(tasks(name), pools[name]["rows"], strict=True):
            assert digest(json.dumps(task)) == pool["task"]
            start = perf_counter()
            u = encoder.vector(task[0])
            scores.append(
                {
                    k: [max((float(v @ u) for v in docs[i]), default=None) for i in pool["ids"]]
                    for k, docs in vectors.items()
                }
            )
            timings.append(1000 * (perf_counter() - start))
        group["median_ms"] = round(median(timings), 3)
        group["scores"] = scores
        output[name] = group
        print(name, group["prepare_s"], group["median_ms"], flush=True)
    save(ROOT / "scores.json", output)


if __name__ == "__main__":
    asyncio.run(run())
