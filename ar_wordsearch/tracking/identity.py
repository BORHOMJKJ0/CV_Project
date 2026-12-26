"""Sheet-replacement detection against the clean lock reference."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..config import PreprocessConfig, TrackingConfig
from ..grid.rules import suppress_rules
from ..preprocess import background_normalize, ink_mask
from ..types import Visibility


@dataclass(frozen=True)
class IdentityCheck:
    suspected: bool
    changed_fraction: float
    quadrants: int


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _ink(gray: np.ndarray, pitch: int) -> np.ndarray:
    """Foreground ink mask robust to global brightness/contrast changes."""
    normalized = background_normalize(gray, float(pitch))
    return ink_mask(
        normalized, PreprocessConfig(), pitch=float(pitch), method="adaptive"
    )


def _cell_mismatch(reference: np.ndarray, current: np.ndarray) -> float:
    """Minimum XOR/union fraction of two cell ink masks over ±1 px shifts.

    A tiny translation tolerance keeps identical glyphs from being flagged
    while different letters, erased strokes or new printed content differ
    strongly even though most of the cell is white paper.
    """
    ref = reference > 0
    cur = current > 0
    h, w = ref.shape
    if h == 0 or w == 0:
        return 0.0
    min_ink = max(4, int(round(0.002 * h * w)))
    best = 1.0
    for dy in (-1, 0, 1):
        ry0, ry1 = max(0, dy), min(h, h + dy)
        cy0, cy1 = max(0, -dy), min(h, h - dy)
        if ry1 <= ry0:
            continue
        for dx in (-1, 0, 1):
            rx0, rx1 = max(0, dx), min(w, w + dx)
            cx0, cx1 = max(0, -dx), min(w, w - dx)
            if rx1 <= rx0:
                continue
            a = ref[ry0:ry1, rx0:rx1]
            b = cur[cy0:cy1, cx0:cx1]
            union = int(np.count_nonzero(a | b))
            if union < min_ink:
                mismatch = 0.0
            else:
                mismatch = float(np.count_nonzero(a ^ b)) / float(union)
            if mismatch < best:
                best = mismatch
    return best


def check(
    reference: np.ndarray | None,
    current: np.ndarray,
    visibility: Visibility,
    rows: int,
    cols: int,
    pitch: int,
    config: TrackingConfig | None = None,
) -> IdentityCheck:
    config = config or TrackingConfig()
    if reference is None or reference.shape[:2] != current.shape[:2]:
        return IdentityCheck(False, 0.0, 0)
    ref_gray = _gray(reference)
    cur_gray = _gray(current)
    if ref_gray.shape != cur_gray.shape:
        return IdentityCheck(False, 0.0, 0)
    # Printed cell lines are common to both sheets and would dilute the
    # letter difference that reveals a replacement.
    ref_ink = suppress_rules(_ink(ref_gray, pitch), rows, cols)
    cur_ink = suppress_rules(_ink(cur_gray, pitch), rows, cols)
    h, w = cur_ink.shape[:2]
    changed = 0
    valid = 0
    quadrants: set[tuple[int, int]] = set()
    for r in range(rows):
        for c in range(cols):
            if visibility.hidden.size and visibility.hidden[r, c]:
                continue
            x0, x1 = int(c * w / cols), int((c + 1) * w / cols)
            y0, y1 = int(r * h / rows), int((r + 1) * h / rows)
            ref_cell = ref_ink[y0:y1, x0:x1]
            cur_cell = cur_ink[y0:y1, x0:x1]
            if ref_cell.size == 0 or cur_cell.size == 0:
                continue
            valid += 1
            mismatch = _cell_mismatch(ref_cell, cur_cell)
            if mismatch > config.identity_mismatch:
                changed += 1
                qx = 0 if c < cols / 2 else 1
                qy = 0 if r < rows / 2 else 1
                quadrants.add((qy, qx))
    if valid == 0:
        return IdentityCheck(False, 0.0, 0)
    fraction = changed / max(1, valid)
    suspected = (
        fraction >= config.identity_cell_fraction
        and len(quadrants) >= config.identity_quadrants
    )
    return IdentityCheck(suspected, fraction, len(quadrants))
