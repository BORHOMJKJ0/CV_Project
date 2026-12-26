"""Inverse-homography projection of the cached stroke layer onto the frame."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from ..types import Layer, Visibility


def _roi_for_board(G: np.ndarray, layer: Layer, shape: tuple[int, int]) -> Optional[tuple[int, int, int, int]]:
    h, w = shape[:2]
    hb, wb = layer.alpha.shape[:2]
    corners = np.array(
        [[[0.0, 0.0], [wb - 1.0, 0.0], [wb - 1.0, hb - 1.0], [0.0, hb - 1.0]]],
        dtype=np.float64,
    )
    try:
        projected = cv2.perspectiveTransform(corners, G)[0]
    except cv2.error:
        return None
    if not np.all(np.isfinite(projected)):
        return None
    x0 = int(np.floor(projected[:, 0].min())) - 3
    x1 = int(np.ceil(projected[:, 0].max())) + 3
    y0 = int(np.floor(projected[:, 1].min())) - 3
    y1 = int(np.ceil(projected[:, 1].max())) + 3
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return x0, y0, x1, y1


def project_layer(
    view: np.ndarray,
    layer: Layer,
    G: Optional[np.ndarray],
    visibility: Optional[Visibility] = None,
    *,
    occlusion_dilate_px: int = 2,
) -> np.ndarray:
    if G is None or not np.all(np.isfinite(G)):
        return view
    h, w = view.shape[:2]
    roi = _roi_for_board(G, layer, (h, w))
    if roi is None:
        return view
    x0, y0, x1, y1 = roi
    rw, rh = x1 - x0, y1 - y0
    shift = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]], dtype=np.float64)
    G_roi = shift @ G
    try:
        premul = cv2.warpPerspective(
            layer.premul.astype(np.float32),
            G_roi,
            (rw, rh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        alpha = cv2.warpPerspective(
            layer.alpha.astype(np.float32),
            G_roi,
            (rw, rh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    except cv2.error:
        return view
    if visibility is not None and (
        visibility.mask.size or visibility.hidden.size
    ):
        hb, wb = layer.alpha.shape[:2]
        cover_board = np.zeros((hb, wb), dtype=np.uint8)
        if visibility.mask.size:
            if visibility.mask.shape[:2] == (hb, wb):
                cover_board = visibility.mask.copy()
            else:
                cover_board = cv2.resize(
                    visibility.mask, (wb, hb), interpolation=cv2.INTER_NEAREST
                )
        hidden = visibility.hidden
        if hidden is not None and hidden.size:
            hr, hc = hidden.shape[:2]
            for r in range(hr):
                cy0, cy1 = int(r * hb / hr), int((r + 1) * hb / hr)
                for c in range(hc):
                    if not hidden[r, c]:
                        continue
                    cx0, cx1 = int(c * wb / hc), int((c + 1) * wb / hc)
                    cover_board[cy0:cy1, cx0:cx1] = 255
        cover = cv2.warpPerspective(
            cover_board,
            G_roi,
            (rw, rh),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        if occlusion_dilate_px > 0 and np.any(cover):
            size = 2 * int(occlusion_dilate_px) + 1
            kernel = np.ones((size, size), dtype=np.uint8)
            cover = cv2.dilate(cover, kernel, iterations=1)
        covered = cover > 0
        if np.any(covered):
            alpha[covered] = 0.0
            premul[covered] = 0.0
    alpha = np.clip(alpha, 0.0, 1.0)[..., None]
    base = view[y0:y1, x0:x1].astype(np.float32)
    composed = premul + (1.0 - alpha) * base
    out = view.copy()
    out[y0:y1, x0:x1] = np.clip(composed, 0, 255).astype(np.uint8)
    return out
