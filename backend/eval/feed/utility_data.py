"""Blind preparation. Bodies and private journal stay outside the repository."""
import asyncio
import fcntl
import json
import sys
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup

from eval.agent.flash_check import balance
from eval.feed.collect import DIR, ROOT, Meter, judge
from eval.feed.extract import extract
from eval.feed.request_labels import extract as filters

FRESH = json.loads((ROOT / "utility_cases.json").read_text())
SOURCES = ("pyconde-pydata-2025", "fossgis2025")
HOME = DIR / "utility"
Row = dict[str, Any]


def source_cards() -> list[dict[str, str]]:
    path = HOME / "cards.json"
    if path.exists():
        return list(json.loads(path.read_text()))
    cards: list[dict[str, str]] = []
    seen: set[str] = set()
    for source in SOURCES:
        url = f"https://pretalx.com/{source}/schedule/export/schedule.json"
        response = httpx.get(url, timeout=30, follow_redirects=True)
        response.raise_for_status()
        days = response.json()["schedule"]["conference"]["days"]
        talks = [t for d in days for room in d["rooms"].values() for t in room]
        start = len(cards)
        for t in sorted(talks, key=lambda x: sha256(x["title"].encode()).hexdigest()):
            title = t["title"].strip()
            raw = "\n".join(dict.fromkeys(t.get(f) or "" for f in ("abstract", "description")))
            text = BeautifulSoup(raw, "html.parser").get_text(" ", strip=True)
            if len(text) < 250 or title.casefold() in seen or text in seen:
                continue
            seen.update((title.casefold(), text))
            cards.append({"title": title, "text": text})
            if len(cards) == start + 20:
                break
        assert len(cards) == start + 20
    path.write_text(json.dumps(cards, ensure_ascii=False))
    return cards


class Series(Meter):
    def __init__(self, path: Path, live: bool, cap: int):
        path.mkdir(parents=True, exist_ok=True)
        self.lock = (path / "lock").open("w")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.remaining = cap
        super().__init__(live, directory=path)
        self.remaining -= len(self.history)

    async def call(self, key: str, *args: Any, **kwargs: Any) -> Any:
        if key not in self.history:
            if self.remaining <= 0:
                raise RuntimeError("Request cap")
            self.remaining -= 1
        return await super().call(key, *args, **kwargs)

    def usage(self) -> list[Row]:
        return [{k: r[k] for k in ("id", "sig", "tokens", "seconds", "micro")}
                for r in self.history.values()]


async def check(live: bool) -> None:
    if live:
        current = Decimal(await balance())
        print("CNY", current, flush=True)
        if current < 3:
            raise RuntimeError("Balance")


async def prepare(live: bool) -> None:
    await check(live)
    m = Series(HOME / "blind", live, 180)
    cards = source_cards()
    tasks = [[f"{role}, {level}. {stack}. {goal}", []]
             for role, level, stack, _, _, goal, _ in FRESH] + [[r[5], []] for r in FRESH]
    votes = []
    queries = [r[j] for j in (5, 6) for r in FRESH]
    for i in range(0, len(cards), 4):
        votes.extend(await asyncio.gather(*(
            judge(m, k, cards[k], tasks=tasks) for k in range(i, i + 4)
        )))
        print(len(votes), m.used, flush=True)
    for i in range(0, len(cards), 4):
        await asyncio.gather(*(extract(m, k, cards[k]) for k in range(i, i + 4)))
        print("features", i + 4, m.used, flush=True)
    answers = [await filters(m, i, queries) for i in range(len(queries))]
    data = json.dumps({"votes": votes, "filters": answers, "usage": m.usage()}, ensure_ascii=False)
    (HOME / "blind.json").write_text(data)
    print(sha256(data.encode()).hexdigest(), m.used)


if __name__ == "__main__":
    asyncio.run(prepare("--live" in sys.argv))
