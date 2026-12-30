"""Reproduce the factorial comparison, including the other machine reference."""

import json
from statistics import median

from eval.audit.compare import prf
from eval.audit.data import save
from eval.layers.blind import PARENT, deck, labels, supported, token
from eval.layers.run import CATALOG, FLASH, PRO, logs, rows
from eval.layers.sample import HOME, ROOT
from eval.transfer.live import Row


def load(name: str) -> Row:
    return dict(json.loads((ROOT / name).read_text()))


def category(code: str) -> tuple[str, str]:
    parent, _, leaf = code.partition(".")
    if leaf:
        if parent in CATALOG and PARENT.get(leaf) != parent:
            return parent, code
        return parent, leaf if parent in CATALOG else code
    return PARENT.get(code, code), code


def primary() -> Row:
    result = {}
    for k, units in load("primary.json").items():
        branches = {b for u in units for b in u[2:]}
        if not branches <= PARENT.keys():
            raise ValueError(k)
        result[k] = {
            "it": int(bool(units)),
            "subject": [str(i + 1) for i in range(len(units))],
            "root": sorted({PARENT[b] for b in branches}),
            "leaf": sorted(branches),
        }
    return result


def project(arm: str, k: str, raw: Row, source: Row, groups: Row, mapping: Row) -> Row:
    candidates = labels(arm, raw)
    roots = set()
    leaves = set()
    subjects = set()
    missing = 0
    for q in candidates:
        uid = token(k, q)
        if supported(source, q):
            subjects.add(groups[k][uid])
        else:
            missing += 1
            subjects.add("unsupported-" + str(missing))
        for code in q["branches"]:
            if arm == "D2":
                roots.add(mapping[code] or "?" + code)
            else:
                parent, child = category(code)
                roots.add(parent)
                leaves.add(child)
    it = raw.get("it", bool(candidates))
    tech = [t["name"] for t in raw.get("technologies", [])]
    return {
        "it": int(it),
        "subject": sorted(subjects),
        "root": sorted(roots),
        "leaf": sorted(leaves),
        "unsupported": missing,
        "contradiction": it != bool(candidates),
        "unquoted_tools": sum(
            not t or t not in source["title"] + "\n" + source["text"] for t in tech
        ),
    }


def metric(keys: list[str], ref: Row, pred: Row, field: str) -> Row:
    def vals(d: Row, key: str) -> set[str]:
        v = d[key][field]
        return ({"it"} if v else set()) if field == "it" else set(v)

    pairs = [(vals(ref, k), vals(pred, k)) for k in keys]
    return prf(
        sum(len(a & b) for a, b in pairs),
        sum(len(a) for a, b in pairs),
        sum(len(b) for a, b in pairs),
    )


def compare(keys: list[str], ref: Row, batches: list[Row], fields: list[str]) -> Row:
    return {
        f: {
            "runs": [metric(keys, ref, p, f) for p in batches],
            "stable": round(sum(batches[0][k][f] == batches[1][k][f] for k in keys) / len(keys), 4),
        }
        for f in fields
    }


def main() -> None:
    source = rows()
    records = logs()
    claims, codes = deck()
    mapping = load("projection.json")
    groups = load("groups.json")
    if (
        set(mapping) != set(codes)
        or set(groups) != set(claims)
        or any(set(groups[k]) != set(c) for k, c in claims.items())
    ):
        raise ValueError("Incomplete adjudication")
    if not set(mapping.values()) <= set(CATALOG) | {""}:
        raise ValueError("projection")
    base = primary()
    if set(base) != set(source) or len(records) != 216:
        raise ValueError("incomplete")
    for k, items in load("primary.json").items():
        if any(not supported(source[k], {"quote": u[1]}) for u in items):
            raise ValueError(k)

    def get(model: str, arm: str, n: int) -> Row:
        return {
            k: project(
                arm, k, records[f"{model}/{arm}/{n}/{k}"]["answer"] or {}, r, groups, mapping
            )
            for k, r in source.items()
        }

    other = get(FLASH, "review", 0)
    save(ROOT / "review.json", other)
    fields = ["it", "subject", "root", "leaf"]
    disputed = {
        k: {
            "different": [f for f in fields if base[k][f] != other[k][f]],
            "primary": base[k],
            "second": other[k],
        }
        for k in base
        if any(base[k][f] != other[k][f] for f in fields)
    }
    save(ROOT / "disputes.json", disputed)
    result: Row = {}
    outputs: Row = {}
    for name, model, arm in [
        ("flash_d2", FLASH, "D2"),
        ("flash_layers", FLASH, "typed"),
        ("pro_d2", PRO, "D2"),
        ("pro_layers", PRO, "typed"),
    ]:
        batches = [get(model, arm, n) for n in range(2)]
        outputs[name] = batches
        trials = [r for k, r in records.items() if k.startswith(f"{model}/{arm}/")]
        result[name] = {
            "calls": len(trials),
            "failed": sum(t["status"] != "ok" for t in trials),
            "micro": sum(t["micro"] for t in trials),
            "median_s": round(median(t["seconds"] for t in trials), 3),
            "tokens": [sum(t["tokens"][i] for t in trials) for i in [0, 1]],
            **{
                f: sum(v[f] for p in batches for v in p.values())
                for f in ["unsupported", "contradiction", "unquoted_tools"]
            },
        }
        for group in ["real", "synthetic", "all"]:
            keys = [
                k
                for k, d in load("manifest.json").items()
                if group == "all" or (d["source"] == "synthetic") == (group == "synthetic")
            ]
            result[name][group] = {
                label: compare(keys, ref, batches, fields if arm == "typed" else fields[:-1])
                for label, ref in [("primary", base), ("second", other)]
            }
            result.setdefault("agreement", {})[group] = {
                f: metric(keys, base, other, f) for f in fields
            }
    save(ROOT / "outputs.json", outputs)
    save(ROOT / "report.json", result)
    save(
        HOME / "review-claims.json", {k: r["answer"] for k, r in records.items() if "/review/" in k}
    )


if __name__ == "__main__":
    main()
