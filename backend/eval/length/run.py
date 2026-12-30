"""One offline score per goal/event, without any reference labels."""

import asyncio
import fcntl
import json
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

from eval.audit.data import save
from eval.feed import collect as old
from eval.feed.extract import extract
from eval.feed.pairs import PairModel
from eval.fusion import sample as new
from eval.transfer.search_io import append

ROOT = Path(__file__).parent
FILES = {
    "model.onnx": "912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d",
    "tokenizer.json": "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3",
}
REVISION = "6f5ff65298512715a1e669753bc754d2bc8f367b"


def digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def document(card: dict[str, str], subjects: list[dict[str, str]]) -> str:
    return "\n".join([card["title"], *([s["subject"] for s in subjects] or [card["text"]])])


async def run(model: PairModel, path: Path) -> None:
    lock = json.loads((ROOT / "lock.json").read_text())
    existing = {}
    if path.exists():
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            if entry["key"] in existing:
                raise ValueError("Duplicate score")
            existing[entry["key"]] = entry
    output: dict[str, Any] = {"revision": REVISION}
    for name in ("older", "newer"):
        earlier = name == "older"
        tasks = old.profiles if earlier else new.PROFILES
        cards = old.inputs() if earlier else new.inputs()
        meter = old.Meter(False, directory=old.DIR if earlier else new.HOME)
        texts = []
        for i, card in enumerate(cards):
            result = await extract(meter, i, card)
            texts.append(document(card, result["subjects"]))
        output[name] = {"hashes": [digest(json.dumps(c)) for c in cards], "rows": []}
        for j, ((goal, _), row) in enumerate(zip(tasks, lock[name], strict=True)):
            if digest(goal) != row["goal_hash"]:
                raise ValueError("Goal drift")
            records = []
            for i in row["ids"]:
                key = f"{name}/{j}/{i}"
                signature = digest(json.dumps([REVISION, goal, texts[i]]))
                if key not in existing:
                    start = perf_counter()
                    logit, cut = model.score(goal, texts[i])
                    entry = {
                        "key": key,
                        "signature": signature,
                        "logit": logit,
                        "ms": round((perf_counter() - start) * 1000, 3),
                        "cut": cut,
                    }
                    append(path, entry)
                    existing[key] = entry
                if existing[key]["signature"] != signature:
                    raise ValueError("Input drift")
                records.append(existing[key])
            output[name]["rows"].append(records)
            print(name, j, len(existing), flush=True)
    save(ROOT / "scores.json", output)


if __name__ == "__main__":
    root = Path(os.environ["H6_MODEL"])
    with (root / "run.lock").open("w") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run(PairModel(root, files=FILES), root / "scores.jsonl"))
