"""Разовая внешняя диагностика замороженного v0066. Результаты не видны редактору."""

import asyncio
import fcntl
import json
from hashlib import sha256

from eval.transfer.confirm import check
from eval.transfer.live import ROOT, cases
from eval.transfer.optimizer import locked
from eval.transfer.search_io import HOME, Journal


async def run() -> None:
    path = HOME / "v0066.json"
    if (
        sha256(path.read_bytes()).hexdigest()
        != "edd02b4d8a2a952ad48b0992862af6d99e128baa476ee74a706f14ec2da5939b"
    ):
        raise ValueError("Кандидат изменён")
    rows = json.loads((ROOT / "external.json").read_text())
    for split in ("dev", "transfer", "independent"):
        for field in ("id", "title", "text", "url"):
            assert not {r[field] for r in rows if r[field]} & {r[field] for r in cases(split)}
    locked(HOME / "external-inputs.json", {"rows": rows})
    report = await check(Journal(), "v0066", json.loads(path.read_text()), "external", rows, True)
    locked(HOME / "external-report.json", report)


if __name__ == "__main__":
    with (HOME / "calls.jsonl").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run())
