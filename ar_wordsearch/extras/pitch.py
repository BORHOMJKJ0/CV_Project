"""Optional T2 extra: autocorrelation of projection profiles."""

from __future__ import annotations

from typing import Mapping

import numpy as np


def normalized_autocorrelation(profile: np.ndarray) -> np.ndarray:
    x = np.asarray(profile, dtype=np.float64).reshape(-1)
    if x.size < 3:
        return np.zeros(0)
    x = x - float(np.mean(x))
    std = float(np.std(x))
    if std < 1e-4:
        return np.zeros(0)
    x = x / std
    full = np.correlate(x, x, "full")
    max_lag = len(x) - 1
    result = np.zeros(len(x), dtype=np.float64)
    for lag in range(1, len(x)):
        left = x[:-lag]
        right = x[lag:]
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        result[lag] = float(np.dot(left, right) / denom) if denom > 1e-12 else 0.0
    return result


def periodicity(
    profile: np.ndarray,
    axis_scores: Mapping[int, float],
) -> tuple[dict[int, float], float | None, bool]:
    """Re-rank count hypotheses by the strength of their periodicity."""
    x = np.asarray(profile, dtype=np.float64).reshape(-1)
    length = x.size
    corr = normalized_autocorrelation(x)
    adjusted = dict(axis_scores)
    if corr.size == 0:
        return adjusted, None, False
    best_n = None
    best_score = -1.0
    per_n: dict[int, float] = {}
    for n in range(8, 17):
        d = length / n
        if d <= 1:
            continue
        parts: list[float] = []
        weights: list[float] = []
        for m in (1, 2, 3):
            lag = int(round(m * d))
            radius = max(1, int(round(0.04 * d)))
            if lag >= length or lag < 1:
                continue
            lo = max(1, lag - radius)
            hi = min(length - 1, lag + radius)
            if hi < lo:
                continue
            parts.append(float(np.max(corr[lo : hi + 1])))
            weights.append((0.60, 0.25, 0.15)[m - 1])
        if not parts:
            continue
        total_weight = sum(weights[: len(parts)])
        value = sum(p * w for p, w in zip(parts, weights)) / max(1e-9, total_weight)
        per_n[n] = value
        if value > best_score:
            best_score = value
            best_n = n
    if not per_n or best_score < 0.25:
        return adjusted, None, False
    for n, value in per_n.items():
        adjusted[n] = 0.75 * adjusted.get(n, 0.0) + 0.25 * max(0.0, value)
    return adjusted, best_n, True
