"""Temporal stability, focus and visibility gates before reading."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ..config import TrackingConfig
from ..types import Pose, Quality, Visibility


def quad_area(quad: np.ndarray) -> float:
    x = quad[:, 0]
    y = quad[:, 1]
    return abs(0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def displacement(prev_quad: Optional[np.ndarray], quad: Optional[np.ndarray]) -> float:
    if prev_quad is None or quad is None:
        return float("inf")
    a = np.asarray(prev_quad, dtype=np.float64)
    b = np.asarray(quad, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.median(np.linalg.norm(a - b, axis=1)))


def area_change(prev_quad: Optional[np.ndarray], quad: Optional[np.ndarray]) -> float:
    if prev_quad is None or quad is None:
        return float("inf")
    prev = quad_area(prev_quad)
    if prev <= 1e-6:
        return float("inf")
    return abs(quad_area(quad) - prev) / prev


def focus_score(rectified: np.ndarray, rows: int, cols: int, pitch: int) -> float:
    """Median per-cell Laplacian variance on the rectified board."""
    gray = rectified
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F, ksize=3)
    # Fast batched path when the rectified board has the canonical cell grid.
    h, w = lap.shape[:2]
    if (
        rows > 0
        and cols > 0
        and pitch > 0
        and h >= rows * pitch
        and w >= cols * pitch
    ):
        off0 = int(0.12 * pitch)
        off1 = int(pitch - 0.12 * pitch)
        if off1 > off0:
            board = lap[: rows * pitch, : cols * pitch]
            cells = board.reshape(rows, pitch, cols, pitch).transpose(0, 2, 1, 3)
            patches = cells[:, :, off0:off1, off0:off1]
            if patches.size:
                return float(np.median(np.var(patches, axis=(2, 3))))
    values: list[float] = []
    for r in range(rows):
        for c in range(cols):
            x0 = int(c * pitch + 0.12 * pitch)
            x1 = int((c + 1) * pitch - 0.12 * pitch)
            y0 = int(r * pitch + 0.12 * pitch)
            y1 = int((r + 1) * pitch - 0.12 * pitch)
            patch = lap[y0:y1, x0:x1]
            if patch.size:
                values.append(float(np.var(patch)))
    return float(np.median(values)) if values else 0.0


def eligible(
    prev_quad: Optional[np.ndarray],
    pose: Pose,
    rectified: np.ndarray,
    visibility: Visibility,
    dt: float,
    rows: int,
    cols: int,
    pitch: int,
    config: TrackingConfig | None = None,
    *,
    reference_focus: Optional[float] = None,
    focus_value: Optional[float] = None,
) -> Quality:
    config = config or TrackingConfig()
    if not pose.valid or pose.quad is None:
        return Quality(False, False, 0.0, 0.0, "invalid pose")
    scale = float(np.clip(30.0 * max(dt, 1e-3), 0.5, 2.0))
    disp = displacement(prev_quad, pose.quad)
    area = area_change(prev_quad, pose.quad)
    stable = (
        disp <= config.stable_displacement_pitch * pitch * scale
        and area <= config.stable_area_change * scale
    )
    focus = (
        float(focus_value)
        if focus_value is not None
        else focus_score(rectified, rows, cols, pitch)
    )
    if focus_value is not None:
        sharp = focus > 0.0 and (
            reference_focus is None or focus >= 0.50 * reference_focus
        )
    else:
        sharp = focus >= config.min_focus
        if sharp and reference_focus is not None and reference_focus > 1e-6:
            sharp = focus >= 0.50 * reference_focus
    visible = float(visibility.fraction if visibility is not None else 0.0)
    visible_ok = visible >= config.min_visible_fraction
    reason = ""
    if not stable:
        reason = "sheet moving"
    elif not sharp:
        reason = "wait for focus"
    elif not visible_ok:
        reason = "insufficient clear cells"
    return Quality(stable, sharp, visible, focus, reason)
