"""Public development sample with locked source order. No access to test data."""

import json
import re
from pathlib import Path

import httpx

from eval.audit.data import HOME as AUDIT
from eval.audit.data import clean, digest, grams, parse, save, words
from eval.transfer.teaching import folds

ROOT = Path(__file__).parent
HOME = AUDIT.parent / "h5"
PROFILES = json.loads((ROOT / "profiles.json").read_text())
SOURCES = {
    "devops": "https://devopsconf.io/moscow/2025/abstracts",
    "team": "https://teamleadconf.ru/moscow/2025/abstracts",
    "front": "https://frontendconf.ru/moscow/2025/abstracts",
}


def build() -> None:
    HOME.mkdir(exist_ok=True, parents=True)
    prior = (
        [r for group in folds() for r in group]
        + json.loads((AUDIT / "development.json").read_text())
        + list(json.loads((AUDIT.parent / "layers/inputs.json").read_text()).values())
    )
    titles = {tuple(words(r["title"])) for r in prior}
    known = [grams(r["text"]) for r in prior]
    rows = []
    for src, url in SOURCES.items():
        path = HOME / src
        if not path.exists():
            response = httpx.get(url, timeout=60, follow_redirects=True)
            response.raise_for_status()
            path.write_bytes(response.content)
        count = 0
        for uid, title, text, _ in sorted(
            parse("ru", path.read_text()), key=lambda x: digest("H5" + str(x[0]))
        ):
            title, text = clean(title), clean(text)
            if (
                not title
                or not 120 <= len(text) <= 1200
                or re.search(r"@|https?://|\+\d[\d ()-]{8,}", title + text)
            ):
                continue
            g = grams(text)
            key = tuple(words(title))
            if (
                not g
                or key in titles
                or any(len(g & a) >= 0.8 * min(len(g), len(a)) for a in known if a)
            ):
                continue
            titles.add(key)
            known.append(g)
            rows.append((src, uid, {"title": title, "text": text}))
            count += 1
            if count == 20:
                break
        if count != 20:
            raise ValueError((src, count))
    rows.sort(key=lambda r: digest(r[2]["title"]))
    manifest = [
        {"source": src, "uid": uid, "hash": digest(json.dumps(row))} for src, uid, row in rows
    ]
    lock = ROOT / "manifest.json"
    if lock.exists() and json.loads(lock.read_text()) != manifest:
        raise ValueError("Drift")
    save(lock, manifest)
    save(HOME / "inputs.json", [r[2] for r in rows])


def inputs() -> list[dict[str, str]]:
    rows = json.loads((HOME / "inputs.json").read_text())
    manifest = json.loads((ROOT / "manifest.json").read_text())
    if [digest(json.dumps(r)) for r in rows] != [x["hash"] for x in manifest] or len(rows) != 60:
        raise ValueError("Drift")
    return list(rows)


if __name__ == "__main__":
    build()
