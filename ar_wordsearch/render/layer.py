"""Cached translucent word-stroke layer in canonical board coordinates."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import cv2
import numpy as np

from ..config import RenderConfig, bgr_palette
from ..types import Board, Layer, Result


def _cell_center(row: int, col: int, pitch: int, ss: int) -> tuple[int, int]:
    return (
        int(round(((col + 0.5) * pitch - 0.5) * ss)),
        int(round(((row + 0.5) * pitch - 0.5) * ss)),
    )


def _align_roi(
    min_x: int,
    min_y: int,
    max_x: int,
    max_y: int,
    ss: int,
    width_px: int,
    height_px: int,
) -> Optional[tuple[int, int, int, int]]:
    """Clamp a supersampled bounding box to board pixels on ss-grid lines."""
    full_w = width_px * ss
    full_h = height_px * ss
    x0 = max(0, min_x) // ss * ss
    y0 = max(0, min_y) // ss * ss
    x1 = min(full_w, ((min(full_w, max_x) + ss - 1) // ss) * ss)
    y1 = min(full_h, ((min(full_h, max_y) + ss - 1) // ss) * ss)
    if x1 <= x0 or y1 <= y0:
        return None
    if x0 >= full_w or y0 >= full_h or x1 <= 0 or y1 <= 0:
        return None
    return x0, y0, x1, y1


def _stroke_mask_roi(
    path_cells: Sequence[tuple[int, int]],
    rows: int,
    cols: int,
    pitch: int,
    thickness: int,
    supersample: int,
) -> Optional[tuple[np.ndarray, int, int]]:
    """Build only the board-space ROI touched by a path's stroke."""
    ss = max(1, supersample)
    width_px, height_px = cols * pitch, rows * pitch
    if not path_cells or width_px <= 0 or height_px <= 0:
        return None
    centers_ss = [
        _cell_center(r, c, pitch, ss) for r, c in path_cells
    ]
    line_width = max(1, thickness * ss)
    radius = max(1, line_width // 2)
    pad = max(line_width, radius) + 2 * ss
    min_x = min(x for x, _ in centers_ss) - pad
    max_x = max(x for x, _ in centers_ss) + pad
    min_y = min(y for _, y in centers_ss) - pad
    max_y = max(y for _, y in centers_ss) + pad
    roi = _align_roi(min_x, min_y, max_x, max_y, ss, width_px, height_px)
    if roi is None:
        return None
    x0_ss, y0_ss, x1_ss, y1_ss = roi
    rw_ss, rh_ss = x1_ss - x0_ss, y1_ss - y0_ss
    centers = [
        (x - x0_ss, y - y0_ss) for x, y in centers_ss
    ]
    mask = np.zeros((rh_ss, rw_ss), dtype=np.uint8)
    if len(centers) == 1:
        cv2.circle(mask, centers[0], radius, 255, -1, cv2.LINE_AA)
    else:
        for a, b in zip(centers, centers[1:]):
            cv2.line(mask, a, b, 255, line_width, cv2.LINE_AA)
        cv2.circle(mask, centers[0], radius, 255, -1, cv2.LINE_AA)
        cv2.circle(mask, centers[-1], radius, 255, -1, cv2.LINE_AA)
    rw, rh = rw_ss // ss, rh_ss // ss
    if ss > 1:
        mask = cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_AREA)
    x0, y0 = x0_ss // ss, y0_ss // ss
    return mask, x0, y0


def _stroke_mask(
    path_cells: Sequence[tuple[int, int]],
    rows: int,
    cols: int,
    pitch: int,
    thickness: int,
    supersample: int,
) -> np.ndarray:
    """Full-board stroke mask helper (kept for callers/tests that need it)."""
    full = np.zeros((rows * pitch, cols * pitch), dtype=np.uint8)
    built = _stroke_mask_roi(
        path_cells, rows, cols, pitch, thickness, supersample
    )
    if built is None:
        return full
    tile, x0, y0 = built
    h, w = tile.shape[:2]
    full[y0 : y0 + h, x0 : x0 + w] = tile
    return full


def _blend_over(
    premul: np.ndarray,
    alpha: np.ndarray,
    x0: int,
    y0: int,
    coverage: np.ndarray,
    colour: np.ndarray,
    opacity: float,
) -> None:
    h, w = coverage.shape[:2]
    region_premul = premul[y0 : y0 + h, x0 : x0 + w]
    region_alpha = alpha[y0 : y0 + h, x0 : x0 + w]
    a = (opacity * coverage)[..., None]
    region_premul[...] = a * colour + (1.0 - a) * region_premul
    region_alpha[...] = a[..., 0] + (1.0 - a[..., 0]) * region_alpha


def make_layer(
    board: Board,
    results: Sequence[Result],
    selected: Mapping[int, int],
    config: RenderConfig | None = None,
    *,
    key: tuple = (),
    free_mode: bool = False,
) -> Layer:
    config = config or RenderConfig()
    h = board.grid.height
    w = board.grid.width
    premul = np.zeros((h, w, 3), dtype=np.float32)
    alpha = np.zeros((h, w), dtype=np.float32)
    palette = bgr_palette(config)
    if not palette:
        palette = ((255, 255, 255),)
    # Stable colour by first distinct query text.
    colour_by_text: dict[str, tuple[int, int, int]] = {}
    next_colour = 0
    for result in results:
        text = result.query.text
        if text not in colour_by_text:
            colour_by_text[text] = palette[next_colour % len(palette)]
            next_colour += 1
    thickness = max(1, int(round(config.thickness_ratio * board.grid.pitch)))
    for result in results:
        if not result.found or not result.paths:
            continue
        colour = np.asarray(colour_by_text.get(result.query.text, palette[0]), dtype=np.float32)
        index = int(selected.get(result.query.id, 0))
        if index < 0 or index >= len(result.paths):
            index = 0
        path = result.paths[index]
        built = _stroke_mask_roi(
            path.cells,
            board.rows,
            board.cols,
            board.grid.pitch,
            thickness,
            config.supersample,
        )
        if built is not None:
            tile, x0, y0 = built
            coverage = tile.astype(np.float32) / 255.0
            _blend_over(
                premul, alpha, x0, y0, coverage, colour, config.opacity
            )
        if free_mode and path.direction is None:
            _add_free_markers(
                premul, alpha, path.cells, board.grid.pitch, config, colour
            )
    return Layer(premul=premul, alpha=alpha, key=tuple(key))


def _add_free_markers(
    premul: np.ndarray,
    alpha: np.ndarray,
    cells: Sequence[tuple[int, int]],
    pitch: int,
    config: RenderConfig,
    colour: np.ndarray,
) -> None:
    """White start/end disks with dark 1..L labels for a B2 polyline."""
    if not cells:
        return
    ss = max(1, config.supersample)
    hb, wb = alpha.shape[:2]
    radius = max(3, int(round(0.17 * pitch)))
    positions = [cells[0]]
    labels = ["1"]
    if len(cells) > 1:
        positions.append(cells[-1])
        labels.append(str(len(cells)))
    white = np.array([245.0, 245.0, 245.0], dtype=np.float32)
    dark = np.array([20.0, 22.0, 26.0], dtype=np.float32)
    for (r, c), label in zip(positions, labels):
        cx = int(round(((c + 0.5) * pitch - 0.5)))
        cy = int(round(((r + 0.5) * pitch - 0.5)))
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.35 * ss, max(1, ss)
        )
        org_x = cx * ss - tw // 2
        org_y = cy * ss + th // 2
        min_x = min(cx * ss - radius * ss, org_x - 2 * ss)
        max_x = max(cx * ss + radius * ss, org_x + tw + 2 * ss)
        min_y = min(cy * ss - radius * ss, org_y - th - 2 * ss)
        max_y = max(cy * ss + radius * ss, org_y + baseline + 2 * ss)
        roi = _align_roi(min_x, min_y, max_x, max_y, ss, wb, hb)
        if roi is None:
            continue
        x0_ss, y0_ss, x1_ss, y1_ss = roi
        rw_ss, rh_ss = x1_ss - x0_ss, y1_ss - y0_ss
        rw, rh = rw_ss // ss, rh_ss // ss
        x0, y0 = x0_ss // ss, y0_ss // ss
        disk = np.zeros((rh_ss, rw_ss), dtype=np.uint8)
        cv2.circle(
            disk,
            (cx * ss - x0_ss, cy * ss - y0_ss),
            radius * ss,
            255,
            -1,
            cv2.LINE_AA,
        )
        if ss > 1:
            disk = cv2.resize(disk, (rw, rh), interpolation=cv2.INTER_AREA)
        cov = disk.astype(np.float32) / 255.0
        _blend_over(premul, alpha, x0, y0, cov, white, 0.95)
        # Dark label on the white disk.
        text = np.zeros((rh_ss, rw_ss), dtype=np.uint8)
        cv2.putText(
            text,
            label,
            (org_x - x0_ss, org_y - y0_ss),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35 * ss,
            (255,),
            max(1, ss),
            cv2.LINE_AA,
        )
        if ss > 1:
            text = cv2.resize(text, (rw, rh), interpolation=cv2.INTER_AREA)
        tcov = text.astype(np.float32) / 255.0
        _blend_over(premul, alpha, x0, y0, tcov, dark, 1.0)
