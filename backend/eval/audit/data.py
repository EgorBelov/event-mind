"""Public schedules. Keep source material outside version control."""

import csv
import json
import os
import re
from hashlib import sha256
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import httpx
from bs4 import BeautifulSoup

from eval.transfer.teaching import folds

ROOT = Path(__file__).parent
HOME = Path(os.environ.get("Q2I_AUDIT_DIR", "/workspace/event-mind-review/audit"))
URL = {
    "ru": "https://highload.ru/moscow/2024/abstracts",
    "devx": "https://raw.githubusercontent.com/devoxx/mobile-client/master/devoxx-france-android-client/assets/cache-presentations.json",
    "hay": "https://www.hayfestival.com/m-206-hay-festival-2025.aspx",
    "hol": "https://holyjs.ru/archive/2026%20Autumn/talks/",
    "fos": "https://fosdem.org/2025/schedule/xml",
    "rmg": "https://www.rmg.co.uk/whats-on",
    "gold.zip": "https://cso.kmi.open.ac.uk/cso-classifier/downloads/GoldStandard.zip",
}
LIMIT = {"ru": 40, "devx": 40, "hay": 20, "hol": 35, "fos": 55, "rmg": 20}
PILOT = {"ru": 10, "devx": 10, "hay": 6}


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def save(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def clean(value: str) -> str:
    return " ".join(BeautifulSoup(value or "", "html.parser").get_text(" ", strip=True).split())


def parse(src: str, body: str) -> Any:
    if src == "fos":
        if "<!DOCTYPE" in body:
            raise ValueError("DTD")
        for el in ElementTree.fromstring(body).iter("event"):
            yield (
                el.get("id"),
                el.findtext("title"),
                el.findtext("abstract") or el.findtext("description"),
                [el.findtext("track")],
            )
    elif src == "devx":
        for t in json.loads(body):
            yield (
                t["id"],
                t["title"],
                t["summary"],
                [t.get("track"), *[v["name"] for v in t.get("tags", [])]],
            )
    else:
        soup: Any = BeautifulSoup(body, "html.parser")
        if src == "rmg":
            for item in soup.select(".event-teaser"):
                a = item.select_one(".event-teaser__link")
                desc = item.select_one(".event-teaser__description")
                if a and desc:
                    yield digest(a["href"])[:16], a.text, desc.text, []
        elif src == "hol":
            for t in json.loads(soup.select_one("#__NEXT_DATA__").text)["props"]["pageProps"][
                "talks"
            ]:
                yield (
                    t["talkId"],
                    t["name"]["ru"],
                    (t.get("longDescription") or {}).get("ru") or t["shortDescription"]["ru"],
                    [v[0] for v in t["topics"]],
                )
        elif src == "ru":
            for item in soup.select(".thesis__item"):
                a = item.select_one(".thesis__item-title-link")
                if a and item.select_one(".thesis__text"):
                    yield (
                        a["href"].split("/")[-1],
                        a.text,
                        item.select_one(".thesis__text").get_text(" "),
                        [
                            item.parent.select_one(".thesis__block-title")
                            .text.split("(")[0]
                            .strip(),
                            *[v.text.strip() for v in item.select(".thesis__tag")],
                        ],
                    )
        else:
            for item in soup.select(".progData"):
                if item.select_one(".subtitle") and item.select_one(".progItemContent"):
                    yield (
                        item.select_one(".progItemContent")["id"],
                        item.select_one(".subtitle").text,
                        item.select_one(".progItemContent").get_text(" "),
                        [],
                    )


def words(value: str) -> list[str]:
    return re.findall(r"\w+", value.casefold())


def grams(value: str) -> set[tuple[str, ...]]:
    w = words(value)
    return {tuple(w[i : i + 5]) for i in range(len(w) - 4)}


def build() -> None:
    raw = HOME / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {}
    seen = {" ".join(words(r["title"])) for group in folds() for r in group}
    prior = [grams(r["text"]) for group in folds() for r in group]
    for src, url in URL.items():
        file = raw / src
        if not file.exists():
            resp = httpx.get(url, follow_redirects=True, timeout=60)
            resp.raise_for_status()
            file.write_bytes(resp.content)
        if src == "gold.zip":
            manifest[src] = sha256(file.read_bytes()).hexdigest()
            continue
        candidates: list[dict[str, Any]] = []
        rows = list(parse(src, file.read_text()))
        for uid, title, body, tags in rows:
            title, body = clean(title), clean(body)
            if (
                not title
                or not 120 <= len(body) <= 2400
                or re.search(r"@|https?://|\+\d[\d ()-]{8,}", body + title)
            ):
                continue
            candidates.append(
                {
                    "id": f"{src}-{uid}",
                    "title": title,
                    "text": body,
                    "tags": list(filter(bool, tags)),
                }
            )
        chosen = []
        for row in sorted(candidates, key=lambda x: digest(x["id"])):
            key = " ".join(words(row["title"]))
            g = grams(row["text"])
            if (
                not g
                or key in seen
                or any(len(g & a) >= 0.8 * min(len(g), len(a)) for a in prior if a)
            ):
                continue
            seen.add(key)
            prior.append(g)
            chosen.append(row)
        split = "development" if src in PILOT else "museum" if src == "rmg" else "test"
        sample = chosen[: LIMIT[src]]
        manifest[src] = {
            "url": url,
            "split": split,
            "parsed": len(rows),
            "eligible": len(candidates),
            "unique": len(chosen),
            "records": [(r["id"], digest(json.dumps(r, sort_keys=True))) for r in sample],
        }
        for i, r in enumerate(sample):
            out.append(
                dict(
                    **r,
                    split=split,
                    pilot=i < PILOT.get(src, 0),
                    blind=digest("blind1" + r["id"])[:12],
                )
            )
    print({k: len(v["records"]) for k, v in manifest.items() if isinstance(v, dict)})
    if "rmg" in manifest:
        supplement = ROOT / "museum.json"
        group = manifest.pop("rmg")
        if supplement.exists() and json.loads(supplement.read_text()) != json.loads(
            json.dumps(group)
        ):
            raise ValueError("Museum source drift")
        save(supplement, group)
    lock = ROOT / "manifest.json"
    if lock.exists() and json.loads(lock.read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("Source drift")
    if len({r["id"] for r in out}) != len(out) or len(out) < 100:
        raise ValueError("Sample")
    save(lock, manifest)
    save(
        HOME / "pilot.json", [{k: r[k] for k in ("id", "title", "text")} for r in out if r["pilot"]]
    )
    for split in ["development", "test", "museum", "first"]:
        subset = [r for r in out if r["split"] == split]
        if split == "first":
            subset = [r for r in out if r["pilot"]]
        else:
            save(HOME / (split + ".json"), subset)
        if (HOME / (split + ".csv")).exists():
            continue
        with (HOME / (split + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(
                [
                    "Код",
                    "Название",
                    "Описание",
                    "ИТ-программа (да/нет/спорно)",
                    "Самостоятельные предметы через |",
                    "Цитаты через |",
                    "Рубрики через |",
                    "Комментарий",
                ]
            )
            for r in sorted(subset, key=lambda x: x["blind"]):
                writer.writerow(
                    [
                        r["blind"],
                        *[
                            ("'" + v if v.startswith(("=", "+", "-", "@")) else v)
                            for v in (r["title"], r["text"])
                        ],
                        "",
                        "",
                        "",
                        "",
                        "",
                    ]
                )


if __name__ == "__main__":
    build()
