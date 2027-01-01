"""Frozen UTILITY feed transfer. Never send provider requests without --live."""

import argparse
import asyncio
import json
from hashlib import sha256
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

from eval.feed import switch_labels
from eval.feed.collect import ROOT, inputs, judge
from eval.feed.compare import catalog
from eval.feed.extract import extract
from eval.feed.utility_check import ENC, feed, summary
from eval.feed.utility_data import HOME, Row, Series, check

SOURCES = ("europython-2024", "pyconde-pydata-2024", "fossgis2024")
STORE = HOME / "transfer24"
CASES = json.loads((ROOT / "transfer_cases.json").read_text())


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def canonical(text: str) -> str:
    return " ".join(text.casefold().split())


def cards() -> list[dict[str, str]]:
    path = STORE / "cards.json"
    if path.exists():
        return list(json.loads(path.read_text()))
    old = inputs() + switch_labels.cards() + json.loads((HOME / "cards.json").read_text())
    seen = {canonical(t) for card in old for t in (card["title"], card["text"])}
    result: list[dict[str, str]] = []
    for source in SOURCES:
        url = f"https://pretalx.com/{source}/schedule/export/schedule.json"
        response = httpx.get(url, timeout=45, follow_redirects=True)
        response.raise_for_status()
        days = response.json()["schedule"]["conference"]["days"]
        talks = [t for day in days for room in day["rooms"].values() for t in room]
        start = len(result)
        for t in sorted(talks, key=lambda t: digest(t["title"])):
            title = t["title"].strip()
            raw = "\n".join(dict.fromkeys(t.get(f) or "" for f in ("abstract", "description")))
            text = BeautifulSoup(raw, "html.parser").get_text(" ", strip=True)
            keys = {canonical(title), canonical(text)}
            if not title or len(text) < 250 or keys & seen:
                continue
            seen.update(keys)
            result.append({"title": title, "text": text})
            if len(result) == start + 15:
                break
        assert len(result) == start + 15
    STORE.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False))
    return result


def freeze(path: Path, data: str) -> None:
    if path.exists():
        if path.read_text() != data:
            raise ValueError("Frozen snapshot changed")
    else:
        path.write_text(data)


async def run(stage: str, live: bool) -> None:
    rows = cards()
    hashes = [digest(json.dumps(row)) for row in rows]
    assert len(set(hashes)) == 45
    lock = ROOT / "transfer_blind.json"
    await check(live)
    if stage == "blind":
        meter = Series(STORE / stage, live, 135)
        tasks = [
            [f"{role}, {level}. {stack}. {goal}", []] for role, level, stack, _, _, goal in CASES
        ]
        votes = []
        for i in range(0, len(rows), 5):
            votes.extend(
                await asyncio.gather(
                    *(judge(meter, k, rows[k], tasks=tasks) for k in range(i, i + 5))
                )
            )
            print(len(votes), meter.used, flush=True)
        data = json.dumps(
            {
                "votes": votes,
                "usage": sorted(meter.usage(), key=lambda item: item["id"]),
                "cases": digest(json.dumps(CASES)),
            },
            separators=(",", ":"),
        )
        freeze(lock, data)
        print(digest(data))
        return
    blind = json.loads(lock.read_text())
    refs = blind["votes"]
    assert hashes == [r["hash"] for r in refs] and blind["cases"] == digest(json.dumps(CASES))
    meter = Series(STORE / "rank", live, 65)
    for i in range(0, len(rows), 5):
        await asyncio.gather(*(extract(meter, k, rows[k]) for k in range(i, i + 5)))
        assert all(f"event/{k}" in meter.history for k in range(i, i + 5))
        print("events", i + 5, meter.used, flush=True)
    events, _ = await catalog(meter, ENC, rows)
    output: Row = {}
    for mode in ("feed", "switch"):
        results = []
        for i in range(0, len(CASES), 5):
            results.extend(
                await asyncio.gather(
                    *(feed(meter, events, refs, CASES, k, mode, False) for k in range(i, i + 5))
                )
            )
        output[mode] = {"rows": results, "summary": summary(results)}
        print(mode, summary(results), flush=True)
    freeze(
        ROOT / "transfer_rank.json",
        json.dumps(
            {
                "output": output,
                "usage": sorted(meter.usage(), key=lambda item: item["id"]),
                "blind": digest(lock.read_text()),
            },
            separators=(",", ":"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["blind", "rank"])
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.stage, args.live))
