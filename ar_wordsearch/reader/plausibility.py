"""Board-level letter plausibility gate.

Grid detection checks geometry and periodicity; a framed dot lattice can pass
that geometric test and still contain no letters at all.  This gate checks that
the cells actually contain letter-like glyphs using reader geometry/ink
features plus read validity/confidence, without consulting the requested word
list (so a genuine board where every query word is absent is still accepted).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from ..config import PreprocessConfig, ReaderConfig
from ..grid.rules import suppress_rules
from ..preprocess import ink_mask
from ..types import Grid, Read
from .glyph import Glyph, extract_glyph


@dataclass(frozen=True)
class PlausibilityResult:
    ok: bool
    valid_fraction: float
    plausible_fraction: float
    mean_confidence: float
    reason: str = ""


def _cell_mask(rectified: np.ndarray, grid: Grid, language: str) -> np.ndarray:
    gray = rectified
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if language == "ar":
        scale = 2
        p = grid.pitch * scale
        gray = cv2.resize(
            gray,
            (gray.shape[1] * scale, gray.shape[0] * scale),
            interpolation=cv2.INTER_CUBIC,
        )
        pre = PreprocessConfig()
        mask = ink_mask(gray, pre, pitch=p, method="otsu")
        if float(np.mean(mask > 0)) < 0.005:
            mask = ink_mask(gray, pre, pitch=p, method="adaptive")
        return mask
    p = grid.pitch
    pre = PreprocessConfig()
    mask = ink_mask(gray, pre, pitch=p, method="adaptive")
    if float(np.mean(mask > 0)) < 0.005:
        mask = ink_mask(gray, pre, pitch=p, method="otsu")
    return mask


def _plausible_from_read_metadata(
    reads: Optional[Sequence[Read]],
    total: int,
    config: ReaderConfig,
) -> Optional[float]:
    """Fast plausibility path when glyph geometry is already attached.

    ``observe_board``/``read_cell`` extract every glyph once and store its
    height and ink ratio in ``Read.features``; re-thresholding the whole board
    and re-extracting every glyph just to count the same condition was a large
    per-frame cost.
    """
    if not reads or not all("_glyph_present" in read.features for read in reads):
        return None
    plausible = 0
    for read in reads[:total]:
        if float(read.features.get("_glyph_present", 0.0)) < 0.5:
            continue
        height = float(read.features.get("_glyph_height", 0.0))
        ink_ratio = float(read.features.get("_glyph_ink_ratio", 0.0))
        if height >= config.glyph_min_height and ink_ratio >= config.glyph_min_ink_ratio:
            plausible += 1
    return plausible / float(total)


def board_plausibility(
    rectified: np.ndarray,
    grid: Grid,
    reads: Sequence[Read],
    config: ReaderConfig | None = None,
    *,
    language: str = "en",
    plausible_reads: Optional[Sequence[Read]] = None,
) -> PlausibilityResult:
    """Assess whether the cells look like printed letters, not dots/decoration.

    ``rectified`` must be in the same orientation as ``grid``/``reads``.
    ``plausible_reads`` may supply raw cell reads whose attached glyph metrics
    correspond to the same rectified frame (e.g. live voting calls where
    ``reads`` is the voted subset).
    """
    config = config or ReaderConfig()
    total = max(1, grid.rows * grid.cols)
    valid = sum(1 for read in reads if read.valid and read.letter != "?")
    valid_fraction = valid / float(total)
    confidences = [float(read.confidence) for read in reads if read.valid]
    mean_confidence = float(np.mean(confidences)) if confidences else 0.0
    if language == "ar":
        # Arabic body/dot logic already rejects featureless cells; dot-lattice
        # protection here relies on validity and confidence.
        plausible_fraction = valid_fraction
    else:
        source_reads = reads if plausible_reads is None else plausible_reads
        cached = _plausible_from_read_metadata(source_reads, total, config)
        if cached is not None:
            plausible_fraction = cached
        else:
            mask = suppress_rules(
                _cell_mask(rectified, grid, language), grid.rows, grid.cols
            )
            p = grid.pitch
            plausible = 0
            for r in range(grid.rows):
                for c in range(grid.cols):
                    cell = mask[r * p : (r + 1) * p, c * p : (c + 1) * p]
                    glyph = extract_glyph(cell, config)
                    if not isinstance(glyph, Glyph):
                        continue
                    x0, y0, x1, y1 = glyph.bbox
                    inner_h = max(1, glyph.mask.shape[0])
                    height = (y1 - y0) / float(inner_h)
                    if (
                        height >= config.glyph_min_height
                        and glyph.ink_ratio >= config.glyph_min_ink_ratio
                    ):
                        plausible += 1
            plausible_fraction = plausible / float(total)

    reason = ""
    ok = True
    if valid_fraction < config.board_min_valid_fraction:
        ok = False
        reason = "not a letter grid: too few valid reads"
    elif plausible_fraction < config.board_min_plausible_fraction:
        ok = False
        reason = "not a letter grid: too few letter-like glyphs"
    elif mean_confidence < config.board_min_mean_confidence:
        ok = False
        reason = "not a letter grid: low letter confidence"
    return PlausibilityResult(
        ok=ok,
        valid_fraction=float(valid_fraction),
        plausible_fraction=float(plausible_fraction),
        mean_confidence=float(mean_confidence),
        reason=reason,
    )


__all__ = ["PlausibilityResult", "board_plausibility"]
