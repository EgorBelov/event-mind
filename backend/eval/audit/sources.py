"""Полнота на зафиксированных карточках и неравномерных локальных RSS."""

import json
from pathlib import Path
from unittest.mock import patch

import feedparser

from eventmind.infrastructure.sources.habr import parse_habr_html
from eventmind.infrastructure.sources.rss import RssSource


def rss(groups: list[list[int]], limit: int) -> list[int]:
    fixtures = {}
    for i, ids in enumerate(groups):
        body = "".join(
            f"<item><title>ИТ {n}</title><link>https://example.org/{n}</link></item>" for n in ids
        )
        fixtures[f"feed{i}"] = feedparser.parse(
            f'<rss version="2.0"><channel>{body}</channel></rss>'.encode()
        )
    with patch.object(feedparser, "parse", side_effect=lambda url, **_: fixtures[url]):
        drafts = RssSource(list(fixtures))._fetch_sync(limit)
    return [int(str(d.source_url).split("/")[-1]) for d in drafts]


def check() -> dict[str, list[int]]:
    html = Path(__file__).with_name("habr.html").read_text()
    habr = parse_habr_html(html)
    return {
        "habr": [int(str(d.source_url).rstrip("/").split("/")[-1]) for d in habr],
        "dev": rss([[1, 2, 3, 4], []], 4),
        "test": rss([[5, 6, 7, 8, 9], [5, 10], [11]], 7),
        "balanced": rss([[1, 2, 3], [4, 5, 6]], 4),
    }


if __name__ == "__main__":
    print(json.dumps(check()))
