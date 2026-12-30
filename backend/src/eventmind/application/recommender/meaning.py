"""One private event profile per ingestion, shared across accounts."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ValidationError

from eventmind.application.ingestion.normalizer import NormalizedResult
from eventmind.application.ingestion.schemas import Subject
from eventmind.application.ports.embedding import EmbeddingProvider
from eventmind.domain.events.directions import CATALOG
from eventmind.domain.events.entities import Event
from eventmind.domain.recommender.scoring import cosine_similarity


class Meaning(BaseModel):
    version: Literal["h1"] = "h1"
    encoder: str
    original: str
    subjects: list[Subject]
    context: list[str]
    technologies: list[str]
    nearest: list[str]
    raw_vector: list[float]
    subject_vectors: list[list[float]]
    branch_vectors: list[list[float]]


async def build_meaning(
    encoder: EmbeddingProvider, title: str, text: str, analysis: NormalizedResult
) -> Meaning:
    original = title + "\n" + text
    subjects = analysis.subjects
    # Catalog entries are shared in the encoder cache. Never assign a hard label.
    raw, *rest = await encoder.embed_texts(
        [
            original,
            *[s.subject for s in subjects],
            *[s.direction or s.subject for s in subjects],
            *CATALOG,
        ]
    )
    n = len(subjects)
    if len(rest) != 2 * n + len(CATALOG) or any(
        len(v) != encoder.dimension or not all(map(math.isfinite, v)) or not any(v)
        for v in [raw, *rest]
    ):
        raise ValueError("Invalid event vectors")
    catalog = rest[2 * n :]
    indices = [
        max(range(len(catalog)), key=lambda i: cosine_similarity(v, catalog[i]))
        for v in rest[n : 2 * n]
    ]
    return Meaning(
        encoder=encoder.model_version,
        original=original,
        subjects=subjects,
        context=analysis.context,
        technologies=analysis.tech_stack,
        nearest=[CATALOG[i] for i in indices],
        raw_vector=raw,
        subject_vectors=rest[:n],
        branch_vectors=[catalog[i] for i in indices],
    )


def relevance(user: list[float], event: Event, version: str) -> float | None:
    if event.meaning is None:
        return None
    try:
        p = Meaning.model_validate(event.meaning)
    except ValidationError:
        return None
    vectors = [p.raw_vector, *p.subject_vectors, *p.branch_vectors]
    if (
        p.encoder != version
        or len(p.subject_vectors) != len(p.branch_vectors)
        or any(len(v) != len(user) or not all(map(math.isfinite, v)) for v in vectors)
    ):
        return None
    raw = cosine_similarity(user, p.raw_vector)
    # A branch is supporting evidence, never sufficient on its own.
    focus = max(
        (
            0.8 * cosine_similarity(user, s) + 0.2 * cosine_similarity(user, b)
            for s, b in zip(p.subject_vectors, p.branch_vectors, strict=True)
        ),
        default=raw,
    )
    return (raw + focus) / 2
