"""Fresh development only. No imports of reserved data."""

import json
import re
from pathlib import Path

import httpx

from eval.audit.data import HOME as AUDIT
from eval.audit.data import clean, digest, grams, parse, save, words
from eval.transfer.teaching import folds

ROOT = Path(__file__).parent
HOME = AUDIT.parent / "layers"
SOURCES = {
    "qmo": ("https://mobiusconf.com/archive/2025%20Autumn/talks/", "hol"),
    "qhe": ("https://heisenbug.ru/archive/2025%20Spring/talks/", "hol"),
    "qte": ("https://teamleadconf.ru/moscow/2024/abstracts", "ru"),
    "qla": ("https://www.hayfestival.com/m-209-hay-festival-2025.aspx", "hay"),
}


def build() -> None:
    HOME.mkdir(exist_ok=True)
    prior = [r for group in folds() for r in group] + json.loads(
        (AUDIT / "development.json").read_text()
    )
    titles = {tuple(words(r["title"])) for r in prior}
    known = [grams(r["text"]) for r in prior]
    rows = []
    for key, (url, kind) in SOURCES.items():
        file = HOME / key
        if not file.exists():
            resp = httpx.get(url, timeout=60, follow_redirects=True)
            resp.raise_for_status()
            file.write_bytes(resp.content)
        n = 0
        for uid, title, text, _ in sorted(
            parse(kind, file.read_text()), key=lambda r: digest("layers" + str(r[0]))
        ):
            title, text = clean(title), clean(text)
            g = grams(text)
            if (
                not title
                or not 120 <= len(text) <= 900
                or re.search(r"@|https?://|\+\d[\d ()-]{8,}", title + text)
            ):
                continue
            if (
                not g
                or tuple(words(title)) in titles
                or any(len(g & a) >= 0.8 * min(len(g), len(a)) for a in known if a)
            ):
                continue
            rows.append({"source": key, "uid": str(uid), "title": title, "text": text})
            known.append(g)
            titles.add(tuple(words(title)))
            n += 1
            if n == 4:
                break
        if n != 4:
            raise ValueError((key, n))
    for i, (title, text) in enumerate(json.loads((ROOT / "synthetic.json").read_text())):
        rows.append({"source": "synthetic", "uid": str(i), "title": title, "text": text})
    manifest = {}
    for i, r in enumerate(sorted(rows, key=lambda x: digest(x["title"])), 1):
        r["id"] = str(i)
        manifest[str(i)] = {
            "source": r["source"],
            "uid": r["uid"],
            "hash": digest(r["title"] + "\n" + r["text"]),
        }
    lock = ROOT / "manifest.json"
    if lock.exists() and json.loads(lock.read_text()) != manifest:
        raise ValueError("Source drift")
    save(lock, manifest)
    save(HOME / "inputs.json", {r["id"]: {"title": r["title"], "text": r["text"]} for r in rows})


if __name__ == "__main__":
    build()
