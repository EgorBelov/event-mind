"""Обучение объединения семантических прогнозов без текстовых правил."""

import json
from typing import Any

import numpy as np

from eval.transfer.architectures import Verdict, combine, grounded, prepared
from eval.transfer.dispatch import FORMAT, ROUTER, SPECIALISTS, Route
from eval.transfer.eligibility import CLASSIFY
from eval.transfer.live import _DIRECTIONS, DISCIPLINE, Row, SupportedEvent
from eval.transfer.semantic_graph import guide
from eval.transfer.semantic_io import Session, digest
from eval.transfer.semantic_steps import inputs
from eval.transfer.teaching import training
from eventmind.application.ingestion.normalizer import canonical


def features(labels: list[list[str]], topic: str, mode: str) -> list[float]:
    vals = [1.0]
    for p in labels:
        vals.append(float(topic in p))
        if mode != "agreement":
            vals.append(1 / (1 + p.index(topic)) if topic in p else 0)
        if mode == "size":
            vals.append(float(len(p)))
    return vals


def fit(data: list[tuple[list[float], bool]]) -> Any:
    # Логистическая регрессия со стандартным L2 и свободным смещением.
    x = np.array([v for v, _ in data])
    y = np.array([float(v) for _, v in data])
    beta = np.zeros(x.shape[1])
    reg = np.eye(len(beta))
    reg[0, 0] = 0
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ beta))
        gradient = x.T @ (p - y) + reg @ beta
        curvature = x.T @ ((p * (1 - p))[:, None] * x) + reg
        step = np.linalg.solve(curvature, gradient)
        beta -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return beta


async def stack(j: Session, rows: list[Row], spec: Row, n: int) -> Row:
    banks = {r["id"]: training(r) for r in rows}
    corpus = {r["id"]: r for r in rows}
    for bank in banks.values():
        corpus.update({r["id"]: r for r in bank})
    texts = inputs(list(corpus.values()))
    base = await j.batch("D2", n, DISCIPLINE, SupportedEvent, texts)
    route = await j.batch("dispatch", n, ROUTER, Route, texts)
    forms = {k: (v["answer"] or {}).get("form") for k, v in route.items()}
    codes = await guide(j)
    prompt = (
        CLASSIFY
        + "\nПрофильные: "
        + _DIRECTIONS
        + "\nАкадемические: "
        + json.dumps(codes)
        + "\n"
        + spec["subject"]
    )
    expert = await j.batch(
        "conditional",
        n,
        prompt,
        Verdict,
        {k: v for k, v in texts.items() if forms[k] in SPECIALISTS},
    )
    routed = {}
    for mode, task in SPECIALISTS.items():
        prompt = (
            FORMAT
            + task
            + "\nПрофильные: "
            + _DIRECTIONS
            + "\nАкадемические: "
            + ", ".join(codes)
            + "\n"
            + spec["routed"]
        )
        routed.update(
            await j.batch(
                "specialist",
                n,
                prompt,
                Verdict,
                {k: v for k, v in texts.items() if forms[k] == mode},
            )
        )
    raw = {}
    evidence: Row = {}
    values: Row = {}
    for k, r in corpus.items():
        raw[k] = combine(base[k], route[k])
        evidence[k] = {}
        labels = []
        if k in expert:
            for item in (base[k], expert[k], routed[k]):
                if item is not base[k]:
                    raw[k] = combine(raw[k], item)
                a = grounded(r, item)["answer"] or {}
                topics = []
                for t, q in zip(a.get("topics", []), a.get("topic_evidence", []), strict=True):
                    code = canonical([t])[0]
                    evidence[k][code] = q
                    topics.append(code)
                labels.append(topics)
        values[k] = {t: features(labels, t, spec["mode"]) for t in evidence[k]}
    weights: Row = {}
    final = {}
    for k, bank in banks.items():
        key = digest([r["id"] for r in bank])
        if key not in weights:
            pairs = [
                (x, t in canonical(r["topics"])) for r in bank for t, x in values[r["id"]].items()
            ]
            weights[key] = fit(pairs).tolist()
        selected = [t for t, x in values[k].items() if np.dot(x, weights[key]) >= 0]
        if raw[k]["answer"]:
            raw[k]["answer"].update(
                topics=selected, topic_evidence=[evidence[k][t] for t in selected]
            )
        final[k] = grounded(corpus[k], raw[k])
    data = prepared(rows, {k: base[k] for k in banks}, {"final": final})
    data["weights"] = weights
    data["pred"]["eligibility"] = {k: ["event"] if k in expert else [] for k in banks}
    data["pred"]["retrieved"] = {k: list(values[k]) for k in banks}
    return data
