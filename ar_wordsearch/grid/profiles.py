"""Projection-profile scoring and grid-dimension inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import cv2
import numpy as np

from ..config import GridConfig
from .rules import AxisRules, scan_rules


@dataclass(frozen=True)
class BorderTrim:
    y0: int
    y1: int
    x0: int
    x1: int
    support: tuple[float, float, float, float]  # top, bottom, left, right


@dataclass(frozen=True)
class CountResult:
    rows: int
    cols: int
    score: float
    axis_x: float
    axis_y: float
    occupancy: float
    centered: float
    trim: BorderTrim
    alternatives: tuple[tuple[int, int, float], ...] = field(default_factory=tuple)


def smooth_profile(profile: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    profile = np.asarray(profile, dtype=np.float32).reshape(1, -1)
    if profile.size == 0:
        return np.zeros(0, dtype=np.float64)
    if sigma <= 0:
        return profile.reshape(-1).astype(np.float64)
    smoothed = cv2.GaussianBlur(profile, (0, 0), sigmaX=sigma, sigmaY=0)
    return smoothed.reshape(-1).astype(np.float64)


def axis_score(profile: np.ndarray, count: int, sigma: float = 1.5) -> float:
    """Score how well *count* cells explain a 1-D ink profile."""
    profile = smooth_profile(profile, sigma)
    length = profile.size
    if length < count or count <= 0:
        return 0.0
    d = length / float(count)
    maxima: list[float] = []
    for i in range(count):
        center = (i + 0.5) * d
        lo = max(0, int(np.floor(center - 0.30 * d)))
        hi = min(length, int(np.ceil(center + 0.30 * d)) + 1)
        if hi <= lo:
            maxima.append(0.0)
        else:
            maxima.append(float(np.max(profile[lo:hi])))
    p = float(np.mean(maxima)) if maxima else 0.0
    valleys: list[float] = []
    for i in range(1, count):
        center = i * d
        lo = max(0, int(np.floor(center - 0.08 * d)))
        hi = min(length, int(np.ceil(center + 0.08 * d)) + 1)
        if hi > lo:
            valleys.append(float(np.mean(profile[lo:hi])))
    v = float(np.mean(valleys)) if valleys else 0.0
    p90 = float(np.percentile(profile, 90)) if length else 0.0
    if p90 <= 1e-9:
        return 0.0
    u = float(np.mean([m >= 0.35 * p90 for m in maxima])) if maxima else 0.0
    return float(np.clip((p - v) / (p + 1e-6), 0.0, 1.0) * u)


def _line_runs(line: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    active = np.asarray(line >= threshold, dtype=bool)
    runs: list[tuple[int, int]] = []
    start: Optional[int] = None
    for i, value in enumerate(active):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(active)))
    return runs


def _side_support(line: np.ndarray, threshold: float = 0.60) -> float:
    if line.size == 0:
        return 0.0
    return float(np.mean(line >= threshold))


def trim_frame(mask: np.ndarray, config: GridConfig | None = None) -> BorderTrim:
    """Locate the dense black frame and return the interior bounds.

    A candidate that already describes the inner edge has no dense outer line;
    in that case its bounds are left untouched and the support is low.
    """
    config = config or GridConfig()
    h, w = mask.shape[:2]
    if h < 8 or w < 8:
        return BorderTrim(0, h, 0, w, (0.0, 0.0, 0.0, 0.0))
    row_frac = np.mean(mask > 0, axis=1).astype(np.float64)
    col_frac = np.mean(mask > 0, axis=0).astype(np.float64)
    limit_y = max(1, int(0.14 * h))
    limit_x = max(1, int(0.14 * w))

    def first_run(line: np.ndarray, limit: int) -> tuple[int, float]:
        best_end = 0
        best_support = 0.0
        for start, end in _line_runs(line[:limit], 0.55):
            support = _side_support(line[start:end], 0.70)
            if end - start >= 1 and support > best_support:
                best_support = support
                best_end = end
        return best_end, best_support

    top_end, top_support = first_run(row_frac, limit_y)
    bottom_end, bottom_support = first_run(row_frac[::-1], limit_y)
    left_end, left_support = first_run(col_frac, limit_x)
    right_end, right_support = first_run(col_frac[::-1], limit_x)

    y0 = min(top_end, max(0, limit_y - 1)) if top_end else 0
    y1 = h - min(bottom_end, max(0, limit_y - 1)) if bottom_end else h
    x0 = min(left_end, max(0, limit_x - 1)) if left_end else 0
    x1 = w - min(right_end, max(0, limit_x - 1)) if right_end else w
    if y1 - y0 < 16 or x1 - x0 < 16:
        y0, y1, x0, x1 = 0, h, 0, w
    return BorderTrim(
        y0=y0,
        y1=y1,
        x0=x0,
        x1=x1,
        support=(float(top_support), float(bottom_support), float(left_support), float(right_support)),
    )


def _merge_rule_trim(
    trim: BorderTrim, rows: Optional[AxisRules], cols: Optional[AxisRules]
) -> BorderTrim:
    """Take the frame bounds from the outer rules on every ruled axis.

    ``trim_frame`` keeps the strongest line near each edge, which on a ruled
    board can be the first interior line instead of the frame.
    """
    top, bottom, left, right = trim.support
    y0, y1, x0, x1 = trim.y0, trim.y1, trim.x0, trim.x1
    if rows is not None:
        y0, y1 = rows.start, rows.end
        top, bottom = rows.support
    if cols is not None:
        x0, x1 = cols.start, cols.end
        left, right = cols.support
    return BorderTrim(y0=y0, y1=y1, x0=x0, x1=x1, support=(top, bottom, left, right))


def _integral(mask: np.ndarray) -> np.ndarray:
    return cv2.integral((mask > 0).astype(np.uint8), sdepth=cv2.CV_64F)


def _rect_sum(integral: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> float:
    return float(
        integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    )


def measure_cells(
    mask: np.ndarray, rows: int, cols: int, trim: BorderTrim
) -> tuple[float, float]:
    """Return occupancy and centering fractions for a count hypothesis."""
    interior = mask[trim.y0 : trim.y1, trim.x0 : trim.x1]
    h, w = interior.shape[:2]
    if h < rows or w < cols:
        return 0.0, 0.0
    integral = _integral(interior)
    cell_h = h / float(rows)
    cell_w = w / float(cols)
    plausible = 0
    centered = 0
    total = rows * cols
    for r in range(rows):
        for c in range(cols):
            x0f = c * cell_w
            x1f = (c + 1) * cell_w
            y0f = r * cell_h
            y1f = (r + 1) * cell_h
            # central 84%: 8% margin on each side
            ix0 = int(np.floor(x0f + 0.08 * cell_w))
            ix1 = int(np.ceil(x1f - 0.08 * cell_w))
            iy0 = int(np.floor(y0f + 0.08 * cell_h))
            iy1 = int(np.ceil(y1f - 0.08 * cell_h))
            ix0, ix1 = max(0, ix0), min(w, ix1)
            iy0, iy1 = max(0, iy0), min(h, iy1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            area = (ix1 - ix0) * (iy1 - iy0)
            ink = _rect_sum(integral, ix0, iy0, ix1, iy1)
            fraction = ink / max(1.0, area)
            if 0.012 <= fraction <= 0.52:
                plausible += 1
            if ink <= 0:
                continue
            # centroid of the cropped central region
            xs = np.arange(ix0, ix1, dtype=np.float64) + 0.5
            ys = np.arange(iy0, iy1, dtype=np.float64) + 0.5
            sub = (interior[iy0:iy1, ix0:ix1] > 0).astype(np.float64)
            col_mass = sub.sum(axis=0)
            row_mass = sub.sum(axis=1)
            cx = float(np.dot(xs, col_mass) / max(1.0, col_mass.sum()))
            cy = float(np.dot(ys, row_mass) / max(1.0, row_mass.sum()))
            center_x = (x0f + x1f) / 2.0
            center_y = (y0f + y1f) / 2.0
            if abs(cx - center_x) <= 0.26 * cell_w and abs(cy - center_y) <= 0.26 * cell_h:
                centered += 1
    return plausible / max(1, total), centered / max(1, total)


def infer_counts(
    mask: np.ndarray,
    config: GridConfig | None = None,
    *,
    use_pitch: bool = False,
    gray: Optional[np.ndarray] = None,
) -> Optional[CountResult]:
    """Infer rows and columns from a candidate-warp ink mask.

    The mask is expected to contain the candidate's black frame, or to be an
    already-trimmed interior.  The result carries the three strongest
    alternative dimension pairs for diagnostics.

    When cell lines are printed, a ruled axis is counted from its lines and the
    lines are removed before letter occupancy is measured.  Pass the ``gray``
    warp behind ``mask`` so lines fainter than the letters are found too.
    """
    config = config or GridConfig()
    trim = trim_frame(mask, config)
    rules = scan_rules(mask, config, gray=gray)
    row_rules = rules.rows if rules is not None else None
    col_rules = rules.cols if rules is not None else None
    if rules is not None:
        for axis_rules in (row_rules, col_rules):
            if axis_rules is not None and not (
                config.count_min <= axis_rules.count <= config.count_max
            ):
                return None
        trim = _merge_rule_trim(trim, row_rules, col_rules)
        mask = rules.clean
    interior = mask[trim.y0 : trim.y1, trim.x0 : trim.x1]
    h, w = interior.shape[:2]
    if h < 16 or w < 16:
        return None
    x_profile = np.mean(interior > 0, axis=0)
    y_profile = np.mean(interior > 0, axis=1)
    counts = range(config.count_min, config.count_max + 1)
    axis_x = {n: axis_score(x_profile, n, config.profile_smooth_sigma) for n in counts}
    axis_y = {n: axis_score(y_profile, n, config.profile_smooth_sigma) for n in counts}
    # Probe a wider diagnostic range so an unsupported true count (e.g. 17x17)
    # is rejected instead of aliasing onto an allowed 8..16 hypothesis.
    probe_min = max(2, int(config.count_probe_min))
    probe_max = max(probe_min, int(config.count_probe_max))
    probe_counts = range(probe_min, probe_max + 1)
    probe_x = {n: axis_score(x_profile, n, config.profile_smooth_sigma) for n in probe_counts}
    probe_y = {n: axis_score(y_profile, n, config.profile_smooth_sigma) for n in probe_counts}
    for axis_rules, probe_scores, supported_scores in (
        (col_rules, probe_x, axis_x),
        (row_rules, probe_y, axis_y),
    ):
        if axis_rules is not None:
            continue
        unsupported = {
            n: s for n, s in probe_scores.items()
            if not (config.count_min <= n <= config.count_max)
        }
        if unsupported:
            best_n, best_s = max(unsupported.items(), key=lambda item: (item[1], -item[0]))
            best_supported = max(supported_scores.values()) if supported_scores else 0.0
            if best_s > best_supported + max(0.0, config.count_probe_margin):
                return None
    if use_pitch:
        from ..extras.pitch import periodicity

        axis_x, _, _ = periodicity(x_profile, axis_x)
        axis_y, _, _ = periodicity(y_profile, axis_y)

    # Printed lines are direct evidence of the count; do not let the letter
    # profile vote for a different one.
    if col_rules is not None:
        axis_x = {col_rules.count: col_rules.quality}
    if row_rules is not None:
        axis_y = {row_rules.count: row_rules.quality}

    def shortlist(scores: dict[int, float]) -> list[int]:
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        top = [n for n, _ in ranked[:3]]
        cutoff = ranked[0][1] - 0.05 if ranked else 0.0
        top.extend(n for n, s in ranked[3:] if s >= cutoff)
        return sorted(set(top))

    x_candidates = shortlist(axis_x)
    y_candidates = shortlist(axis_y)
    candidates: list[tuple[int, int, float, float, float, float]] = []
    for rows in y_candidates:
        for cols in x_candidates:
            occ, centered = measure_cells(mask, rows, cols, trim)
            if axis_x[cols] < config.min_axis_score or axis_y[rows] < config.min_axis_score:
                continue
            if occ < config.min_occupancy or centered < config.min_centered:
                continue
            # Count selection rewards profile regularity and cell content.
            score = 0.40 * (axis_x[cols] + axis_y[rows]) / 2.0 + 0.30 * occ + 0.30 * centered
            candidates.append((rows, cols, score, axis_x[cols], axis_y[rows], occ))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[2], reverse=True)
    rows, cols, score, ax, ay, occ = candidates[0]
    _, _, _, _, _, _ = candidates[0]
    # Recompute centered for the winner (measure_cells returns it).
    occ_win, centered_win = measure_cells(mask, rows, cols, trim)
    alternatives = tuple((r, c, s) for r, c, s, _, _, _ in candidates[1:6])
    return CountResult(
        rows=rows,
        cols=cols,
        score=float(score),
        axis_x=float(ax),
        axis_y=float(ay),
        occupancy=float(occ_win),
        centered=float(centered_win),
        trim=trim,
        alternatives=alternatives,
    )
