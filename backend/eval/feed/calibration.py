"""Cross-fitted calibration for development only. No fitted model is deployed."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]


def design(pairs: dict[str, Any]) -> Matrix:
    raw = np.stack(
        [np.asarray([x["scores"] for x in pairs[m]], dtype=float) for m in ("H3", "original")],
        axis=-1,
    )
    return np.concatenate([raw, raw - raw.mean(axis=1, keepdims=True)], axis=-1)


def predict(x: Matrix, y: Matrix, i: int, j: int) -> float:
    """Hold out both identities, including during scaling and feature comparison."""
    keep = (np.arange(y.shape[0])[:, None] != i) & (np.arange(y.shape[1])[None, :] != j)
    train = x[keep]
    labels = y[keep]
    center, scale, beta = fit(train, labels)
    value = beta[0] + ((x[i, j] - center) / scale) @ beta[1:]
    return float(1 / (1 + np.exp(-np.clip(value, -40, 40))))


def fit(train: Matrix, labels: Matrix) -> tuple[Matrix, Matrix, Matrix]:
    """Estimate scaling and ridge-logistic coefficients only from supplied training rows."""
    if not np.any(labels) or np.all(labels):
        raise ValueError("Both classes are required")
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    data = np.column_stack([np.ones(len(train)), (train - center) / scale])
    beta = np.zeros(data.shape[1])
    penalty = np.eye(len(beta))
    penalty[0, 0] = 0
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(data @ beta, -40, 40)))
        h = data.T @ ((p * (1 - p))[:, None] * data) + penalty
        step = np.linalg.solve(h, data.T @ (p - labels) + penalty @ beta)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            return center, scale, beta
    raise ArithmeticError("Calibration did not converge")


def cross_fit(pairs: dict[str, Any], grades: list[list[int]]) -> list[list[float]]:
    x = design(pairs)
    y = (np.asarray(grades) >= 2).astype(float)
    if x.shape[:2] != y.shape:
        raise ValueError("Grade matrix does not match scores")
    return [[predict(x, y, i, j) for j in range(y.shape[1])] for i in range(y.shape[0])]
