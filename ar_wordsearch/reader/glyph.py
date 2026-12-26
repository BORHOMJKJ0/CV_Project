"""Glyph isolation, normalization and shape descriptors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

import cv2
import numpy as np

from ..config import ReaderConfig


@dataclass(frozen=True)
class Glyph:
    normalized: np.ndarray
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    area: int
    ink_ratio: float
    features: Mapping[str, float] = field(default_factory=dict)
    reason: str = ""


@dataclass(frozen=True)
class InvalidGlyph:
    reason: str
    mask: Optional[np.ndarray] = None


def _normalize_binary(
    binary: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    canvas_size: int = 32,
    glyph_size: int = 26,
) -> Optional[np.ndarray]:
    """Normalize an already-binary 0/255 mask using its known ink bounds."""
    crop = binary[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    if h < 1 or w < 1:
        return None
    scale = glyph_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)
    resized = (resized > 64).astype(np.float32)
    if new_w > canvas_size or new_h > canvas_size:
        return None
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    x_off = (canvas_size - new_w) // 2
    y_off = (canvas_size - new_h) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    mass = float(canvas.sum())
    if mass <= 1e-6:
        return None
    ys2, xs2 = np.nonzero(canvas > 0.5)
    cx = float(xs2.mean()) + 0.5
    cy = float(ys2.mean()) + 0.5
    target = (canvas_size - 1) / 2.0
    tx = float(np.clip(target - cx, -2.0, 2.0))
    ty = float(np.clip(target - cy, -2.0, 2.0))
    if abs(tx) > 1e-3 or abs(ty) > 1e-3:
        M = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty]], dtype=np.float32)
        canvas = cv2.warpAffine(
            canvas, M, (canvas_size, canvas_size),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
    canvas = np.clip(canvas, 0.0, 1.0).astype(np.float32)
    if float(canvas.var()) <= 1e-6:
        return None
    return canvas


def normalize_mask(
    mask: np.ndarray,
    *,
    canvas_size: int = 32,
    glyph_size: int = 26,
) -> Optional[np.ndarray]:
    """Crop a binary glyph and center its ink centroid on a canonical canvas."""
    if mask.size == 0:
        return None
    binary = (mask > 0).astype(np.uint8) * 255
    x, y, w, h = cv2.boundingRect(binary)
    if w <= 0 or h <= 0:
        return None
    return _normalize_binary(
        binary,
        int(x),
        int(y),
        int(x) + int(w),
        int(y) + int(h),
        canvas_size=canvas_size,
        glyph_size=glyph_size,
    )


def _border_strip(component_mask: np.ndarray, cell_w: int, cell_h: int) -> bool:
    ys, xs = np.nonzero(component_mask)
    if xs.size == 0:
        return True
    width = xs.max() - xs.min() + 1
    height = ys.max() - ys.min() + 1
    return width > 0.90 * cell_w or height > 0.90 * cell_h


def extract_glyph(
    cell_mask: np.ndarray,
    config: ReaderConfig | None = None,
    *,
    cell_gray: Optional[np.ndarray] = None,
) -> Glyph | InvalidGlyph:
    """Isolate the main letter component in one cell.

    ``cell_mask`` is expected to be a white-ink / black-background uint8 mask
    produced from the whole rectified board, not from this cell alone.
    """
    config = config or ReaderConfig()
    if cell_mask.dtype == np.uint8:
        mask = cell_mask
    else:
        mask = (cell_mask > 0).astype(np.uint8) * 255
    h, w = mask.shape[:2]
    inset = max(0, config.cell_inset)
    if h <= 2 * inset + 2 or w <= 2 * inset + 2:
        return InvalidGlyph("cell too small")
    inner = mask[inset : h - inset, inset : w - inset]
    if not np.any(inner):
        return InvalidGlyph("empty cell")
    # Identify and remove fragments that clearly belong to a printed rule at
    # the cell boundary.  The supplied boards have no internal rules, but this
    # protects against a frame or a ruled variant.
    clean = inner.copy()
    hh, ww = clean.shape[:2]
    for y in range(min(2, hh)):
        if int(np.count_nonzero(clean[y])) > 0.90 * ww:
            clean[y] = 0
    for y in range(max(0, hh - 2), hh):
        if int(np.count_nonzero(clean[y])) > 0.90 * ww:
            clean[y] = 0
    for x in range(min(2, ww)):
        if int(np.count_nonzero(clean[:, x])) > 0.90 * hh:
            clean[:, x] = 0
    for x in range(max(0, ww - 2), ww):
        if int(np.count_nonzero(clean[:, x])) > 0.90 * hh:
            clean[:, x] = 0

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        clean, connectivity=8, ltype=cv2.CV_32S
    )
    if count <= 1:
        return InvalidGlyph("no connected component")
    cell_area = float(inner.size)
    min_area = max(3.0, config.min_component_area_ratio * cell_area)
    center_x, center_y = ww / 2.0, hh / 2.0
    candidates: list[tuple[float, int]] = []
    for label in range(1, count):
        x, y, cw, ch, area = stats[label]
        if area < min_area:
            continue
        if ch < config.min_component_height_ratio * hh:
            continue
        if ch > config.max_component_height_ratio * hh:
            continue
        # Keep glyphs that reach the inset boundary (e.g. a descending tail);
        # only reject true frame/rule strips that span almost a whole cell.
        # Component stats already provide the exact pixel extents, avoiding a
        # full-mask allocation/nonzero scan per component.
        if cw > 0.90 * ww or ch > 0.90 * hh:
            continue
        cx, cy = centroids[label]
        distance = float(np.hypot(cx - center_x, cy - center_y))
        utility = float(area) / (1.0 + config.main_component_penalty * distance / max(w, h))
        candidates.append((utility, label))
    if not candidates:
        return InvalidGlyph("no plausible letter component")
    candidates.sort(reverse=True)
    utility, label = candidates[0]
    main = (labels == label).astype(np.uint8) * 255
    x0, y0, mw, mh, main_area = (
        int(stats[label, cv2.CC_STAT_LEFT]),
        int(stats[label, cv2.CC_STAT_TOP]),
        int(stats[label, cv2.CC_STAT_WIDTH]),
        int(stats[label, cv2.CC_STAT_HEIGHT]),
        int(stats[label, cv2.CC_STAT_AREA]),
    )
    x1, y1 = x0 + mw, y0 + mh

    # Merge tiny nearby fragments (broken strokes) if they remain inside the
    # cell and do not create a second letter-sized object.
    initial_main_area = main_area
    if len(candidates) > 1:
        ys_main, xs_main = np.nonzero(main)
        main_cx = float(xs_main.mean()) if xs_main.size else 0.0
        main_cy = float(ys_main.mean()) if ys_main.size else 0.0
        for _, other_label in candidates[1:]:
            area = int(stats[other_label, cv2.CC_STAT_AREA])
            if area < max(4.0, 0.05 * initial_main_area):
                continue
            if xs_main.size == 0:
                continue
            ox, oy, ow, oh = (
                int(stats[other_label, cv2.CC_STAT_LEFT]),
                int(stats[other_label, cv2.CC_STAT_TOP]),
                int(stats[other_label, cv2.CC_STAT_WIDTH]),
                int(stats[other_label, cv2.CC_STAT_HEIGHT]),
            )
            ocx, ocy = centroids[other_label]
            if (
                abs(main_cx - float(ocx)) <= config.fragment_distance_ratio * ww
                and abs(main_cy - float(ocy)) <= config.fragment_distance_ratio * hh
            ):
                nx0, ny0 = min(x0, ox), min(y0, oy)
                nx1, ny1 = max(x1, ox + ow), max(y1, oy + oh)
                if nx1 - nx0 <= 0.94 * ww and ny1 - ny0 <= 0.94 * hh:
                    other = (labels == other_label).astype(np.uint8) * 255
                    main = cv2.bitwise_or(main, other)
                    main_area += area
                    x0, y0, x1, y1 = nx0, ny0, nx1, ny1
                    ys_main, xs_main = np.nonzero(main)
                    main_cx = float(xs_main.mean()) if xs_main.size else 0.0
                    main_cy = float(ys_main.mean()) if ys_main.size else 0.0
    ink_ratio = float(main_area) / cell_area
    if ink_ratio < config.min_ink_ratio:
        return InvalidGlyph("too little ink", main)
    if ink_ratio > config.max_ink_ratio:
        return InvalidGlyph("too much ink", main)
    normalized = _normalize_binary(
        main,
        x0,
        y0,
        x1,
        y1,
        canvas_size=config.template_size,
        glyph_size=config.glyph_size,
    )
    if normalized is None:
        return InvalidGlyph("normalization failed", main)
    return Glyph(
        normalized=normalized,
        mask=main,
        bbox=(x0, y0, x1, y1),
        area=int(main_area),
        ink_ratio=ink_ratio,
    )
