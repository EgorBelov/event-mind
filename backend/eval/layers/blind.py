"""Render distinct claims for anonymous semantic grouping without model identities."""

import json

from eval.audit.data import digest, save
from eval.layers.run import CATALOG, logs, rows
from eval.layers.sample import HOME
from eval.transfer.live import Row

PARENT = {child: key for key, (_, children) in CATALOG.items() for child in children}


def labels(arm: str, raw: Row) -> list[Row]:
    if arm == "D2":
        quotes = raw.get("topic_evidence", [])
        return [
            {"question": "", "quote": quotes[i] if i < len(quotes) else "", "branches": [t]}
            for i, t in enumerate(raw.get("topics", []))
        ]
    return list(raw.get("subjects", []))


def token(k: str, q: Row) -> str:
    return digest(json.dumps([k, q["question"].strip(), q["quote"].strip()], ensure_ascii=False))[
        :9
    ]


def supported(r: Row, q: Row) -> bool:
    quote = q["quote"].strip()
    return bool(quote and (quote in r["title"] or quote in r["text"]))


def deck() -> tuple[Row, list[str]]:
    source = rows()
    claims: Row = {}
    codes = set()
    for key, v in logs().items():
        _, arm, _, k = key.split("/")
        raw = v["answer"] or {}
        if arm == "D2":
            codes.update(raw.get("topics", []))
        for q in labels(arm, raw):
            if supported(source[k], q):
                pair = [q["question"].strip(), q["quote"].strip()]
                subset = claims.setdefault(k, {})
                uid = token(k, q)
                if subset.setdefault(uid, pair) != pair:
                    raise ValueError("collision")
    return {k: dict(sorted(claims[k].items())) for k in sorted(claims, key=int)}, sorted(codes)


def main() -> None:
    claims, codes = deck()
    save(HOME / "deck.json", claims)
    save(HOME / "codes.json", codes)
    print(len(codes), sum(map(len, claims.values())))


if __name__ == "__main__":
    main()
