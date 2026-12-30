"""Separate publication effects on frozen calls, with verified session metadata."""

import json
from datetime import datetime
from typing import Any
from urllib.parse import parse_qs, urlsplit

from bs4 import BeautifulSoup

from eval.audit.data import HOME, ROOT, save
from eval.audit.human import inputs, references, score
from eval.transfer.live import Row, SupportedEvent
from eval.transfer.score import supported
from eventmind.application.ingestion.normalizer import canonical, postprocess


def program() -> dict[str, str]:
    soup: Any = BeautifulSoup((HOME / "raw/ru").read_text(), "html.parser")
    result = {}
    for r in inputs():
        if not r["id"].startswith("ru-"):
            continue
        link = soup.select_one(f'a[href$="/abstracts/{r["id"][3:]}"]')
        if " ".join(link.text.split()) != r["title"]:
            raise ValueError("Title drift")
        item = link.parent.parent
        if not item.select_one(".thesis__item-status--adopted"):
            raise ValueError("Not accepted")
        times = {
            datetime.fromisoformat(parse_qs(urlsplit(a["href"]).query)["start"][0])
            .date()
            .isoformat()
            for a in item.select('.thesis__item-schudle a[href*="event_to_calendar.ics"]')
        }
        if len(times) > 1:
            raise ValueError("Ambiguous session")
        result[r["id"]] = next(iter(times), "")
    return result


def main() -> None:
    dates = program()
    rows = inputs()
    ref = references()
    baseline = json.loads((ROOT / "predictions.json").read_text())
    calls = {
        tuple(c["key"].split("/")[:3]): c["answer"]
        for c in map(json.loads, (HOME / "calls.jsonl").read_text().splitlines())
        if "status" in c
    }
    report: Row = {"session_dates": dates}
    for name, role in [("D2", "D2"), ("a0036", "conditional"), ("a0058", "student")]:
        series = []
        pairs = []
        for n in ("0", "1"):
            run: Row = {"topics": {}, "gate": {}}
            checks = {}
            for r in rows:
                k = r["id"]
                source = r["title"] + "\n" + r["text"]
                obj = SupportedEvent.model_validate(calls["D2", n, k])
                if name != "D2":
                    obj.topics = supported(r, calls.get((role, n, k), {}))[0]
                normal = postprocess(obj, source=source)
                if canonical(normal.topics) != baseline[name][int(n)]["topics"][k]:
                    raise ValueError("Publication drift")
                run["topics"][k] = normal.semantic_topics
                run["gate"][k] = bool(normal.semantic_topics)
                if k in dates:
                    bare = obj.model_copy(
                        update={
                            "date": "",
                            "end_at": "",
                            "date_text": "",
                            "city": "unknown",
                            "format": "unknown",
                            "event_type": "unknown",
                        }
                    )
                    # Membership alone supplies no time.
                    confirmed = bare.model_copy(update={"date": dates[k]})
                    a = postprocess(bare, source=source)
                    b = postprocess(confirmed, source=source + "\n" + dates[k])
                    if (
                        a.semantic_topics != b.semantic_topics
                        or a.semantic_topics != normal.semantic_topics
                        or a.is_event
                        or b.date != dates[k]
                    ):
                        raise ValueError(k)
                    checks[k] = [a.is_event, b.is_event]
            series.append(run)
            pairs.append(checks)
        report[name] = {
            "semantic": score(ref, series),
            "publication_pairs": pairs,
            "predictions": [r["topics"] for r in series],
        }
    save(ROOT / "paired.json", report)


if __name__ == "__main__":
    main()
