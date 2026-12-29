"""Локальный поиск по открытым описаниям курсов, без доступа к эталонам."""

import json
import os
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from eval.transfer.live import _DIRECTIONS, Row
from eval.transfer.optimizer import locked
from eval.transfer.search_io import Pause
from eval.transfer.semantic_io import DIR, Session

FILES = {
    "model_quantized.onnx": "66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc",
    "tokenizer.json": "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441",
}


class Description(BaseModel):
    definition: str = Field(description="Развёрнутое определение дисциплины на русском языке")
    learning_outcome: str = Field(description="Какие задачи решает выпускник этого курса?")


async def describe(j: Session, courses: Row) -> Row:
    path = DIR / "descriptions.json"
    if path.exists():
        return dict(json.loads(path.read_text()))
    result = await j.batch(
        "definition",
        0,
        "Ты составляешь справочник университетских курсов по информатике. "
        "Объясни простыми словами суть дисциплины и чему учатся студенты. Пиши по-русски.",
        Description,
        {
            k: f"Чему посвящён учебный курс {k}? Дай определение и результат обучения."
            for k in courses
        },
    )
    out = {}
    for k, item in result.items():
        a = item["answer"]
        if not a or not a["definition"].strip() or a["definition"] == k:
            raise Pause("Нет определения курса")
        out[k] = a["definition"] + " " + a["learning_outcome"]
    locked(path, out)
    return out


class Course(BaseModel):
    subject: str


@lru_cache(maxsize=1)
def model() -> tuple[Any, Any]:
    import onnxruntime as rt  # type: ignore[import-not-found]
    import tokenizers  # type: ignore[import-not-found]

    root = Path(os.environ["Q2I_ENCODER"])
    for f, h in FILES.items():
        if sha256((root / f).read_bytes()).hexdigest() != h:
            raise Pause("Изменился энкодер")
    t = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))
    t.enable_truncation(max_length=128)
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 2
    return rt.InferenceSession(str(root / "model_quantized.onnx"), opt), t


@lru_cache(maxsize=2048)
def encode(text: str) -> Any:
    m, t = model()
    seq = t.encode(text)
    vectors = []
    for chunk in [seq, *seq.overflowing]:
        x = np.asarray([chunk.ids], dtype=np.int64)
        out = m.run(
            None,
            {"input_ids": x, "attention_mask": np.ones_like(x), "token_type_ids": np.zeros_like(x)},
        )[0]
        vectors.append(out.mean(axis=1)[0])
    v = np.mean(vectors, axis=0)
    return v / np.linalg.norm(v)


async def retrieve(j: Session, rows: list[Row], definitions: bool) -> Row:
    path = DIR / "courses.json"
    if not path.exists():
        areas = json.loads((DIR / "curriculum.json").read_text())["areas"]
        keys = sorted(
            {d for a in areas for d in a["disciplines"]}
            | {d.strip() for d in _DIRECTIONS.split(",")}
        )
        raw = await j.batch(
            "course",
            0,
            "Опиши по-русски предмет и задачи учебной дисциплины информатики одним "
            "предложением без названий продуктов.",
            Course,
            {k: k for k in keys},
        )
        if any(not v["answer"] for v in raw.values()):
            raise Pause("Нет описания дисциплины")
        locked(path, {k: v["answer"]["subject"] for k, v in raw.items()})
    courses = json.loads(path.read_text())
    if definitions:
        courses = await describe(j, courses)
    matrix = np.stack([encode(k + " " + d) for k, d in courses.items()])
    labels = list(courses)
    result = {}
    for row in rows:
        scores = matrix @ encode(row["title"] + "\n" + row["text"])
        result[row["id"]] = {labels[i]: courses[labels[i]][:180] for i in np.argsort(-scores)[:10]}
    return result
