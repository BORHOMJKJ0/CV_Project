"""Whole-board recognition into a letter matrix with confidence."""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import cv2
import numpy as np

from ..config import ReaderConfig
from ..grid.rules import suppress_rules
from ..preprocess import ink_mask
from ..tracking.quality import focus_score
from ..types import Board, Grid, Read
from .arabic import ArabicAtlas, observe_arabic_board
from .match import read_cell
from .templates import Bank


def observe_board(
    rectified: np.ndarray,
    grid: Grid,
    bank: Bank,
    config: ReaderConfig | None = None,
    *,
    threshold_method: str | None = None,
    language: str = "en",
    atlas: ArabicAtlas | None = None,
    chamfer_templates=None,
) -> tuple[Read, ...]:
    """Threshold once, crop cells, and return reads in row-major order."""
    if language == "ar":
        if atlas is None:
            raise ValueError("Arabic mode requires an ArabicAtlas")
        return observe_arabic_board(rectified, grid, atlas, config)
    config = config or ReaderConfig()
    gray = rectified
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    p = grid.pitch
    from ..config import PreprocessConfig

    defocused = False
    if config.blur_fallback:
        focus = focus_score(gray, grid.rows, grid.cols, p)
        if focus >= config.blur_fallback_focus:
            # Blurred glyph matching/sharpen recovery is only needed for
            # genuinely defocused frames; disabling it on sharp frames avoids
            # altering crisp unusual fonts (e.g. bold display fonts).
            config = replace(config, blur_fallback=False)
        else:
            defocused = True
    if defocused:
        # Gentle unsharp masking on the rectified board restores edge
        # separation before thresholding defocused cells.  Sharp boards skip
        # this branch entirely.
        gray_f = gray.astype(np.float32)
        blurred = cv2.GaussianBlur(
            gray_f, (0, 0), float(config.blur_sharpen_sigma)
        )
        gray = np.clip(
            gray_f + float(config.blur_sharpen_amount) * (gray_f - blurred),
            0.0,
            255.0,
        ).astype(np.uint8)
    # A whole-board threshold keeps illumination estimates consistent across
    # cells.  The frame is already outside the rectified interior.
    method = threshold_method or "adaptive"
    mask = ink_mask(gray, PreprocessConfig(), pitch=p, method=method)
    # Fall back to Otsu if adaptive produces an implausibly empty board.
    if method == "adaptive" and float(np.mean(mask > 0)) < 0.005:
        mask = ink_mask(gray, PreprocessConfig(), pitch=p, method="otsu")
    mask = suppress_rules(mask, grid.rows, grid.cols, gray=gray)
    reads: list[Read] = []
    for r in range(grid.rows):
        for c in range(grid.cols):
            x0, x1 = c * p, (c + 1) * p
            y0, y1 = r * p, (r + 1) * p
            cell = mask[y0:y1, x0:x1]
            reads.append(
                read_cell(
                    cell,
                    bank,
                    config,
                    chamfer_templates=chamfer_templates,
                )
            )
    return tuple(reads)


def build_board(
    rectified: np.ndarray,
    grid: Grid,
    bank: Bank,
    config: ReaderConfig | None = None,
    *,
    k: int = 0,
    threshold_method: str | None = None,
    language: str = "en",
    atlas: ArabicAtlas | None = None,
    chamfer_templates=None,
) -> Board:
    reads = observe_board(
        rectified,
        grid,
        bank,
        config,
        threshold_method=threshold_method,
        language=language,
        atlas=atlas,
        chamfer_templates=chamfer_templates,
    )
    letters = tuple(read.letter for read in reads)
    from ..grid.cells import build_cells

    return Board(
        grid=grid,
        cells=build_cells(grid),
        reads=reads,
        letters=letters,
        k=k,
    )
