"""Reference-based visibility and hand/pen occlusion masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ..config import PreprocessConfig, TrackingConfig
from ..preprocess import background_normalize, ink_mask
from ..types import Visibility


@dataclass(frozen=True)
class ReferenceModel:
    """Precomputed fixed-reference features reused on every tracked frame."""

    shape: tuple[int, ...]
    normalized: np.ndarray
    ink: np.ndarray
    ink_cell_fractions: np.ndarray
    raw_float: np.ndarray


def prepare_reference(
    reference: np.ndarray,
    pitch: int,
    rows: int,
    cols: int,
    config: Optional[PreprocessConfig] = None,
) -> ReferenceModel:
    """Compute reference-only visibility features once per tracking epoch."""
    pcfg = config or PreprocessConfig()
    normalized = _normalized(reference, pitch, pcfg)
    ink = _ink(reference, pitch, pcfg)
    return ReferenceModel(
        shape=tuple(int(v) for v in reference.shape),
        normalized=normalized,
        ink=ink,
        ink_cell_fractions=_cell_fractions(ink > 0, rows, cols),
        raw_float=np.asarray(reference, dtype=np.float32),
    )


def all_visible(shape: tuple[int, int], rows: int, cols: int) -> Visibility:
    h, w = shape
    return Visibility(
        mask=np.zeros((h, w), dtype=np.uint8),
        hidden=np.zeros((rows, cols), dtype=bool),
        fraction=1.0,
    )


def _normalized(gray: np.ndarray, pitch: float, config: PreprocessConfig) -> np.ndarray:
    return background_normalize(gray, pitch)


def _ink(gray: np.ndarray, pitch: float, config: PreprocessConfig) -> np.ndarray:
    return ink_mask(gray, config, pitch=pitch, method="adaptive")


def _cell_fractions(binary: np.ndarray, rows: int, cols: int) -> np.ndarray:
    out = np.zeros((rows, cols), dtype=np.float64)
    h, w = binary.shape[:2]
    if h == 0 or w == 0 or rows <= 0 or cols <= 0:
        return out
    if h % rows == 0 and w % cols == 0:
        bh, bw = h // rows, w // cols
        cells = binary.reshape(rows, bh, cols, bw)
        return cells.mean(axis=(1, 3), dtype=np.float64)
    for r in range(rows):
        y0, y1 = int(r * h / rows), int((r + 1) * h / rows)
        for c in range(cols):
            x0, x1 = int(c * w / cols), int((c + 1) * w / cols)
            cell = binary[y0:y1, x0:x1]
            if cell.size:
                out[r, c] = float(np.mean(cell > 0))
    return out


def compare(
    reference: Optional[np.ndarray],
    current: np.ndarray,
    rows: int,
    cols: int,
    pitch: int,
    config: TrackingConfig | None = None,
    *,
    reference_model: Optional[ReferenceModel] = None,
) -> Visibility:
    config = config or TrackingConfig()
    if reference is None:
        return all_visible(current.shape[:2], rows, cols)
    if reference.shape[:2] != current.shape[:2]:
        return all_visible(current.shape[:2], rows, cols)
    pcfg = PreprocessConfig()
    reference_compatible = (
        reference_model is not None
        and reference_model.shape == tuple(reference.shape)
        and reference_model.ink_cell_fractions.shape == (rows, cols)
    )
    if reference_compatible:
        assert reference_model is not None
        ref_norm = reference_model.normalized
        ref_ink = reference_model.ink
        ref_fracs = reference_model.ink_cell_fractions
        ref_raw = reference_model.raw_float
    else:
        ref_norm = _normalized(reference, pitch, pcfg)
        ref_ink = _ink(reference, pitch, pcfg)
        ref_fracs = _cell_fractions(ref_ink > 0, rows, cols)
        ref_raw = np.asarray(reference, dtype=np.float32)
    cur_norm = _normalized(current, pitch, pcfg)
    cur_ink = _ink(current, pitch, pcfg)
    delta = cur_norm.astype(np.int16) - ref_norm.astype(np.int16)
    # Positive brightening uses the lower bright-occluder threshold; both
    # thresholds are on the background-normalized image so global exposure
    # changes cancel out.
    diff = (np.abs(delta) > config.occlusion_diff) | (
        delta > config.occlusion_diff_bright
    )
    xor = (ref_ink > 0) ^ (cur_ink > 0)
    support = diff | xor
    residual = support.astype(np.uint8) * 255
    # A uniformly dark hand may survive normalization; add raw dark regions.
    # Compare against the reference directly (a black reference pixel 0 must
    # not turn into a spurious hit), but only near normalized/ink disagreement
    # so a smooth shadow or exposure drop is not mistaken for an occluder.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    support_near = cv2.dilate(support.astype(np.uint8), kernel, iterations=1) > 0
    raw_dark = np.asarray(current, dtype=np.float32) < 0.60 * ref_raw
    residual[raw_dark & support_near] = 255
    residual = cv2.morphologyEx(residual, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (residual > 0).astype(np.uint8), connectivity=8
    )
    min_area = max(4.0, config.occluder_min_area * pitch * pitch)
    blob_area = max(min_area, config.occluder_blob_area * pitch * pitch)
    pen_length = config.occluder_pen_length * pitch
    pen_width = config.occluder_pen_width * pitch
    clean = np.zeros_like(residual)
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < min_area:
            continue
        long_side = max(w, h)
        if long_side < pen_length:
            # A small component confined to one glyph-sized cluster is a
            # content edit, not a hand/pen occluder.
            continue
        # Large coherent blob (hand/object) or long thin fragment (pen).
        is_blob = area >= blob_area
        is_pen = area <= pen_width * long_side
        if is_blob or is_pen:
            clean[labels == label] = 255

    # A bright, nearly uniform occluder (light-skinned hand, glare patch) can
    # normalize to paper brightness: the only residual is that letters vanish
    # while no replacement glyph ink appears.  Mark contiguous multi-cell
    # regions of lost ink as occluded; a same-pose sheet swap replaces old
    # glyphs with new ink and does not satisfy this test.
    cur_fracs = _cell_fractions(cur_ink > 0, rows, cols)
    lost = (ref_fracs >= config.occluder_cell_ink) & (
        cur_fracs <= config.occluder_lost_ink_ratio * ref_fracs
    )
    if bool(lost.any()):
        n_lost, lost_labels, lost_stats, _ = cv2.connectedComponentsWithStats(
            lost.astype(np.uint8), connectivity=8
        )
        min_region = max(1, int(config.occluder_min_region_cells))
        ch, cw = clean.shape[:2]
        for label in range(1, n_lost):
            if int(lost_stats[label, cv2.CC_STAT_AREA]) < min_region:
                continue
            for r, c in np.argwhere(lost_labels == label):
                y0, y1 = int(r * ch / rows), int((r + 1) * ch / rows)
                x0, x1 = int(c * cw / cols), int((c + 1) * cw / cols)
                clean[y0:y1, x0:x1] = 255
    clean = cv2.dilate(clean, kernel, iterations=1)

    hidden = np.zeros((rows, cols), dtype=bool)
    h, w = clean.shape[:2]
    cell_fracs = _cell_fractions(clean > 0, rows, cols)
    for r in range(rows):
        for c in range(cols):
            hidden[r, c] = cell_fracs[r, c] >= config.occlusion_min_area_ratio
    visible_fraction = 1.0 - float(np.mean(hidden)) if hidden.size else 1.0
    return Visibility(mask=clean, hidden=hidden, fraction=visible_fraction)


class VisibilityState:
    """Per-cell temporal persistence for an occlusion mask.

    Newly hidden cells appear immediately.  A previously hidden cell clears
    only after ``occlusion_clear_frames`` consecutive frames whose residual
    area is below ``occlusion_clear_ratio``; this prevents flicker on a static
    hand or noisy mask while keeping the overlay hidden through brief noise.
    """

    def __init__(self) -> None:
        self._hidden: Optional[np.ndarray] = None
        self._clean_counts: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._hidden = None
        self._clean_counts = None

    def update(
        self,
        current: Visibility,
        rows: int,
        cols: int,
        config: TrackingConfig | None = None,
    ) -> Visibility:
        config = config or TrackingConfig()
        if (
            self._hidden is None
            or self._clean_counts is None
            or self._hidden.shape != (rows, cols)
        ):
            self._hidden = np.zeros((rows, cols), dtype=bool)
            self._clean_counts = np.zeros((rows, cols), dtype=np.int32)
        fractions = _cell_fractions(current.mask > 0, rows, cols)
        clear_frames = max(1, int(config.occlusion_clear_frames))
        hidden = np.zeros((rows, cols), dtype=bool)
        for r in range(rows):
            for c in range(cols):
                fraction = fractions[r, c]
                if fraction >= config.occlusion_min_area_ratio:
                    hidden[r, c] = True
                    self._clean_counts[r, c] = 0
                elif self._hidden[r, c]:
                    if fraction < config.occlusion_clear_ratio:
                        self._clean_counts[r, c] += 1
                        if self._clean_counts[r, c] >= clear_frames:
                            hidden[r, c] = False
                            self._clean_counts[r, c] = 0
                        else:
                            hidden[r, c] = True
                    else:
                        hidden[r, c] = True
                        self._clean_counts[r, c] = 0
                else:
                    hidden[r, c] = False
                    self._clean_counts[r, c] = 0
        self._hidden = hidden
        visible_fraction = 1.0 - float(np.mean(hidden)) if hidden.size else 1.0
        return Visibility(
            mask=current.mask.copy(),
            hidden=hidden,
            fraction=visible_fraction,
        )
