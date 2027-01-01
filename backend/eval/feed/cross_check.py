"""Offline cross-encoder evaluation on the unchanged UTILITY packets."""

import argparse
import json
import math
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from eval.feed.admission import archive, measure, ordered, stats
from eval.feed.collect import ROOT
from eval.feed.utility_data import Row
from eventmind.application.recommender.utility import Verdict

MODEL = "model_quint8_avx2.onnx"
FILES = {
    MODEL: "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
    "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
}


class Encoder:
    def __init__(self, path: Path):
        for name, digest in FILES.items():
            if sha256((path / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected {name}")
        ort = import_module("onnxruntime")
        self.tokenizer = import_module("tokenizers").Tokenizer.from_file(
            str(path / "tokenizer.json")
        )
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(path / MODEL), options, providers=["CPUExecutionProvider"]
        )

    def score(self, query: str, documents: list[str]) -> list[float]:
        pairs = self.tokenizer.encode_batch([(query, d) for d in documents])
        features = {
            "input_ids": np.array([p.ids for p in pairs], dtype=np.int64),
            "attention_mask": np.array([p.attention_mask for p in pairs], dtype=np.int64),
        }
        raw = self.session.run(None, features)[0]
        if raw.shape != (len(pairs), 1) or not np.isfinite(raw).all():
            raise ValueError("Invalid logits")
        return [float(v) for v in raw[:, 0]]


def inputs(body: str, size: int) -> tuple[str, list[str]]:
    data = json.loads(json.loads(body)[0][1])
    query = " ".join(data["profile"]["goals"]) if data["mode"] == "feed" else data["query"]
    events = data["events"]
    if not query.strip() or len(events) != size:
        raise ValueError("Invalid packet")
    return query, [events[str(j + 1)] for j in range(size)]


def orders(pool: list[int], flash: list[int], values: list[float]) -> dict[str, list[int]]:
    scores = dict(zip(pool, values, strict=True))
    ranked = sorted(pool, key=scores.__getitem__, reverse=True)
    return {
        "flash": flash,
        "local": [j for j in ranked if scores[j] > 0],
        "rerank": sorted(flash, key=scores.__getitem__, reverse=True),
    }


def separation(values: list[float], useful: list[bool]) -> float | None:
    points = list(zip(values, useful, strict=True))
    wins = [float(a > b) + 0.5 * (a == b) for a, y in points if y for b, z in points if not z]
    return mean(wins) if wins else None


def labels(split: str, key: str, i: int) -> list[int]:
    feed = key in ("feed", "switch")
    if split == "test":
        votes = json.loads((ROOT / "utility_blind.json").read_text())["votes"]
        col = i if feed else i % 8 + 8
    elif key.endswith("_rare"):
        votes = json.loads((ROOT / "absence_labels.json").read_text())["votes"]
        col = i
    else:
        name = {"feed": "regular_votes", "switch": "switch_votes"}.get(key, "machine")
        votes = json.loads((ROOT / f"{name}.json").read_text())
        col = i if feed else i % 8
    result = [v["labels"][col] for v in votes]
    if feed:
        if split == "dev" and key == "feed":
            history = json.loads((ROOT / "regular.json").read_text())[i][6]
        else:
            prev = i ^ 1 if key == "switch" else i
            history = [j for j, r in enumerate(votes) if r["labels"][prev] >= 2][:2]
        for j in history:
            result[j] = 0
    return result


def run(path: Path | None) -> None:
    start = perf_counter()
    model = Encoder(path) if path else None
    load = perf_counter() - start
    output: Row = {}
    times = []
    for split in ("dev", "test"):
        control = json.loads((ROOT / f"utility_{split}.json").read_text())
        bodies = archive(split)
        for call in control["usage"]:
            assert sha256(bodies[call["id"]].encode()).hexdigest() == call["sig"]
        for key, group in control["output"].items():
            rows = []
            for i, saved in enumerate(group["rows"]):
                pool = saved["pool"]
                name = saved["name"]
                ref = labels(split, key, i)
                flash = ordered(pool, Verdict(grades=saved["votes"]))
                old = measure(flash, saved, ref)
                assert all(old[k] == v for k, v in saved["scores"]["flash"].items()), name
                query, documents = inputs(bodies[name], len(pool)) if pool else ("", [])
                if not model:
                    continue
                start = perf_counter()
                values = model.score(query, documents) if pool else []
                duration = perf_counter() - start
                if pool:
                    times.append(duration)
                scores = {
                    k: measure(order, saved, ref)
                    for k, order in orders(pool, flash, values).items()
                }
                rows.append(
                    {
                        "name": name,
                        "scores": scores,
                        "seconds": round(duration, 5),
                        "logits": values,
                        "auc": separation(values, [ref[j] >= 2 for j in pool]),
                    }
                )
            if not model:
                print(split, key, len(group["rows"]), "verified")
                continue
            auc = [r["auc"] for r in rows if r["auc"] is not None]
            output[f"{split}_{key}"] = {
                "rows": rows,
                "summary": stats(rows),
                "mixed": len(auc),
                "auc": mean(auc) if auc else None,
            }
            print(split, key, len(rows), flush=True)
    if model:
        result = {
            "output": output,
            "load": load,
            "median": median(times),
            "p95": sorted(times)[math.ceil(len(times) * 0.95) - 1],
        }
        (ROOT / "cross_check.json").write_text(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    run(parser.parse_args().model)
