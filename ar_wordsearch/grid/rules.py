"""Printed cell lines (rules): detection, counting and removal.

Some puzzles print a line between every row and column.  Those lines put ink
exactly where the projection-profile test expects empty valleys, so a ruled
board needs its own evidence: the lines themselves give the row/column count,
and once they are removed the remaining ink is an ordinary letter grid.

Everything here is a no-op on a board without rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ..config import GridConfig


@dataclass(frozen=True)
class AxisRules:
    """Evenly spaced rules crossing one axis of a candidate warp."""

    count: int
    start: int
    end: int
    quality: float
    support: tuple[float, float]


@dataclass(frozen=True)
class RuleScan:
    rows: Optional[AxisRules]
    cols: Optional[AxisRules]
    clean: np.ndarray


def _line_ink(
    mask: np.ndarray,
    gray: Optional[np.ndarray],
    block: int,
    bridge: int,
    config: GridConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Binary ink used to look for horizontal and vertical lines.

    With ``gray`` available, averaging a few pixels along each direction lifts
    a faint line above the noise, so a lower threshold than the letter one can
    be used.  Otherwise both directions fall back to the letter mask, bridged
    over small gaps.
    """
    if gray is None:
        binary = (mask > 0).astype(np.uint8)
        return (
            cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((1, bridge), np.uint8)),
            cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((bridge, 1), np.uint8)),
        )
    length = bridge + 2
    masks = [
        cv2.adaptiveThreshold(
            cv2.blur(gray, kernel),
            1,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            config.rule_threshold_c,
        )
        for kernel in ((length, 1), (1, length))
    ]
    return masks[0], masks[1]


def _long_runs(binary: np.ndarray, span: int) -> np.ndarray:
    """Keep only horizontal strokes at least ``span`` px long."""
    return cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, np.ones((1, max(3, int(span))), np.uint8)
    )


def _active_runs(coverage: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    active = np.concatenate([[False], coverage >= threshold, [False]])
    edges = np.flatnonzero(active[1:] != active[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _fit_axis(coverage: np.ndarray, config: GridConfig) -> Optional[AxisRules]:
    """Fit an evenly spaced line comb to a per-row coverage profile."""
    size = int(coverage.size)
    runs = _active_runs(coverage, config.rule_min_coverage)
    if len(runs) < 3:
        return None
    centers = np.asarray([(a + b - 1) / 2.0 for a, b in runs])
    gap = float(np.median(np.diff(centers)))
    # The outermost runs are the black frame when they sit on the candidate
    # edge.  A paper-edge candidate has them well inside and is not a frame.
    # Coverage was dilated by one pixel, so step back onto the true edge.
    start, end = 0, size
    first_support = last_support = 0.0
    inner = list(range(len(runs)))
    if centers[0] <= 0.35 * gap:
        start = max(0, runs[0][1] - 1)
        first_support = float(coverage[runs[0][0] : runs[0][1]].max())
        inner = inner[1:]
    if size - 1 - centers[-1] <= 0.35 * gap:
        end = min(size, runs[-1][0] + 1)
        last_support = float(coverage[runs[-1][0] : runs[-1][1]].max())
        inner = inner[:-1]
    if not inner or end - start < 16:
        return None
    lines = centers[inner]
    best: Optional[tuple[float, int]] = None
    for count in range(
        max(2, int(config.count_probe_min)), int(config.count_probe_max) + 1
    ):
        pitch = (end - start) / float(count)
        expected = start + pitch * np.arange(1, count)
        distance = np.abs(lines[:, None] - expected[None, :])
        tolerance = max(2.0, config.rule_position_tolerance * pitch)
        hit = float(np.mean(distance.min(axis=0) <= tolerance))
        explained = float(np.mean(distance.min(axis=1) <= tolerance))
        quality = min(hit, explained)
        if best is None or quality > best[0] + 1e-9:
            best = (quality, count)
    if best is None or best[0] < config.rule_min_quality:
        return None
    return AxisRules(
        count=best[1],
        start=start,
        end=end,
        quality=best[0],
        support=(first_support, last_support),
    )


def scan_rules(
    mask: np.ndarray,
    config: GridConfig | None = None,
    *,
    gray: Optional[np.ndarray] = None,
) -> Optional[RuleScan]:
    """Find cell lines in a candidate-warp ink mask, or None when unruled.

    ``gray`` is the warp the mask came from and makes faint lines visible.
    ``clean`` is the ink mask with the detected rules removed.  Each axis is
    judged on its own, so sheets ruled in only one direction also work.
    """
    config = config or GridConfig()
    h, w = mask.shape[:2]
    if h < 32 or w < 32:
        return None
    across, down = _line_ink(mask, gray, 31, max(1, config.rule_bridge_px) | 1, config)
    # Longer than any glyph stroke even at the largest supported cell.
    horizontal = _long_runs(across, round(config.rule_min_span * w))
    vertical = _long_runs(down.T.copy(), round(config.rule_min_span * h)).T.copy()
    # One pixel of slack keeps a very slightly tilted line in a single run.
    row_coverage = cv2.dilate(horizontal, np.ones((3, 1), np.uint8)).mean(axis=1)
    col_coverage = cv2.dilate(vertical, np.ones((1, 3), np.uint8)).mean(axis=0)
    rows = _fit_axis(row_coverage, config)
    cols = _fit_axis(col_coverage, config)
    if rows is None and cols is None:
        return None
    lines = np.zeros((h, w), dtype=np.uint8)
    if rows is not None:
        lines |= horizontal
    if cols is not None:
        lines |= vertical
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    clean = mask.copy()
    clean[lines > 0] = 0
    return RuleScan(rows=rows, cols=cols, clean=clean)


def suppress_rules(
    mask: np.ndarray,
    rows: int,
    cols: int,
    config: GridConfig | None = None,
    *,
    gray: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Remove cell lines from a rectified board's ink mask.

    The board is already aligned, so a rule can only be a long straight stroke
    close to a cell boundary.  Unless most interior boundaries on an axis carry
    one, the input is returned unchanged.
    """
    config = config or GridConfig()
    h, w = mask.shape[:2]
    if rows < 2 or cols < 2 or h < 4 * rows or w < 4 * cols:
        return mask
    cell_px = min(h / float(rows), w / float(cols))
    across_ink, down_ink = _line_ink(
        mask,
        gray,
        max(15, int(1.25 * cell_px)) | 1,
        max(3, int(round(0.10 * cell_px))) | 1,
        config,
    )

    def boundary_lines(image: np.ndarray, across: int, along: int) -> Optional[np.ndarray]:
        height, width = image.shape[:2]
        pitch = height / float(across)
        cell = width / float(along)
        runs = _long_runs(image, round(1.5 * cell))
        half = max(2, int(round(config.rule_band * pitch)))
        keep = np.zeros(height, dtype=bool)
        ruled = 0
        for k in range(across + 1):
            center = int(round(k * pitch))
            lo, hi = max(0, center - half), min(height, center + half + 1)
            keep[lo:hi] = True
            if 0 < k < across:
                covered = np.any(runs[lo:hi] > 0, axis=0)
                ruled += float(np.mean(covered)) >= config.rule_min_coverage
        if ruled < config.rule_min_quality * (across - 1):
            return None
        runs[~keep] = 0
        return runs

    horizontal = boundary_lines(across_ink, rows, cols)
    vertical = boundary_lines(down_ink.T.copy(), cols, rows)
    if horizontal is None and vertical is None:
        return mask
    lines = np.zeros((h, w), dtype=np.uint8)
    if horizontal is not None:
        lines |= horizontal
    if vertical is not None:
        lines |= vertical.T
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    clean = mask.copy()
    clean[lines > 0] = 0
    return clean


__all__ = ["AxisRules", "RuleScan", "scan_rules", "suppress_rules"]
