"""Pose smoothing in image space, applied before presentation."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import RenderConfig
from ..grid.geometry import compute_homography, is_convex, order_quad


def quad_to_G(quad: np.ndarray, rows: int, cols: int, pitch: int) -> np.ndarray:
    """Refit the B -> F display homography from an ordered F quad.

    The caller supplies the quad in board-corner order (TL, TR, BR, BL of the
    current — possibly 90°/180°/270° rotated — canonical board).  Do not
    re-anchor it to the image's top-left corner here: that silently rotates the
    overlay layer after orientation resolution.
    """
    ordered = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    _, G = compute_homography(ordered, rows, cols, pitch)
    return G


def mean_cell_pitch(quad: np.ndarray, rows: int, cols: int) -> float:
    q = np.asarray(quad, dtype=np.float64)
    horizontal = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2.0
    vertical = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2.0
    return float((horizontal / max(1, cols) + vertical / max(1, rows)) / 2.0)


def stabilize(
    quad: np.ndarray,
    previous: Optional[np.ndarray],
    dt: float,
    rows: int,
    cols: int,
    config: RenderConfig | None = None,
) -> np.ndarray:
    config = config or RenderConfig()
    quad = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    if previous is None or dt <= 0.0 or dt > 0.20:
        return quad
    previous = np.asarray(previous, dtype=np.float64).reshape(4, 2)
    if previous.shape != quad.shape:
        return quad
    pitch = mean_cell_pitch(quad, rows, cols)
    displacement = float(np.median(np.linalg.norm(quad - previous, axis=1)))
    if pitch > 1.0 and displacement > config.fast_displacement_pitch * pitch:
        alpha = config.fast_alpha
    else:
        alpha = 1.0 - float(np.exp(-dt / max(1e-6, config.pose_tau)))
    alpha = float(np.clip(alpha, 0.0, 1.0))
    smoothed = (1.0 - alpha) * previous + alpha * quad
    ordered = order_quad(smoothed, previous)
    if not is_convex(ordered):
        return quad
    return ordered
