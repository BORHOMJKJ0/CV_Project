"""Optional T4 extra: forward–backward Lucas–Kanade consistency check."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def consistent(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    status: np.ndarray,
    pitch_px: float,
    *,
    win: int = 21,
    levels: int = 3,
    iterations: int = 30,
    epsilon: float = 0.01,
    reverse_win: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    p0 = np.asarray(p0, dtype=np.float32).reshape(-1, 2)
    p1 = np.asarray(p1, dtype=np.float32).reshape(-1, 2)
    status = np.asarray(status, dtype=bool).reshape(-1)
    if len(p0) == 0:
        return status, np.zeros(0, dtype=np.float32)
    keep = status & np.all(np.isfinite(p1), axis=1)
    if not np.any(keep):
        return np.zeros(len(p0), dtype=bool), np.full(
            len(p0), np.inf, dtype=np.float32
        )
    # Reverse LK from the forward tracked positions.  Local minima on random
    # or repetitive textures depend on the window/pyramid scale, so rejected
    # points are retried across several window scales and pyramid depths.
    # A patch-similarity fallback validates the remaining forward patches
    # directly (content match plus subpixel phase residual) while still
    # rejecting genuinely inconsistent correspondences.
    explicit_window = reverse_win is not None
    if explicit_window:
        windows = [max(3, int(reverse_win))]
    else:
        base = max(25, int(win))
        raw_windows = [
            base,
            base + 6,
            int(win),
            int(win) - 4,
            int(win) - 8,
            int(win) - 12,
        ]
        windows = []
        for value in raw_windows:
            w = max(3, int(value))
            if w % 2 == 0:
                w += 1
            if w not in windows:
                windows.append(w)
    cutoff = float(np.clip(0.04 * pitch_px, 0.75, 2.0))
    valid = np.zeros(len(p0), dtype=bool)
    errors = np.full(len(p0), np.inf, dtype=np.float32)
    remaining = np.flatnonzero(keep)
    passes: list[tuple[int, int]] = [(w, int(levels)) for w in windows]
    if not explicit_window:
        # Lower/higher pyramid counts occasionally escape a local minimum
        # that persists across all window scales; these passes only touch the
        # still-unresolved subset.
        extra_windows = [base, int(win), int(win) - 4, int(win) - 8]
        seen_passes = set(passes)
        for extra_levels in (max(1, int(levels) + 1), max(1, int(levels) - 1)):
            for value in extra_windows:
                w = max(3, int(value))
                if w % 2 == 0:
                    w += 1
                item = (w, extra_levels)
                if item not in seen_passes:
                    passes.append(item)
                    seen_passes.add(item)
    for rwin, rlevels in passes:
        if remaining.size == 0:
            break
        reverse_pts = p1[remaining].reshape(-1, 1, 2).astype(np.float32).copy()
        bad = ~np.all(np.isfinite(reverse_pts.reshape(-1, 2)), axis=1)
        if np.any(bad):
            reverse_pts[bad, 0, :] = p0[remaining][bad]
        back, back_status, _ = cv2.calcOpticalFlowPyrLK(
            cur_gray,
            prev_gray,
            reverse_pts,
            None,
            winSize=(rwin, rwin),
            maxLevel=rlevels,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                iterations,
                epsilon,
            ),
            flags=0,
        )
        if back is None or back_status is None:
            continue
        back = back.reshape(-1, 2)
        back_status = back_status.reshape(-1).astype(bool)
        window_errors = np.linalg.norm(
            back - p0[remaining], axis=1
        ).astype(np.float32)
        finite = np.isfinite(window_errors)
        better = finite & (window_errors < errors[remaining])
        errors[remaining[better]] = window_errors[better]
        accepted = back_status & finite & (window_errors <= cutoff)
        valid[remaining[accepted]] = True
        remaining = remaining[~accepted]
    if remaining.size and not explicit_window:
        patch_valid, patch_errors = _patch_consistency(
            prev_gray, cur_gray, p0[remaining], p1[remaining], cutoff
        )
        for local, idx in enumerate(remaining):
            if patch_valid[local]:
                valid[idx] = True
                errors[idx] = patch_errors[local]
    errors[~keep] = np.inf
    return valid, errors


def _to_gray_float(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    return arr.astype(np.float32, copy=False)


def _patch_consistency(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    cutoff: float,
    *,
    patch_size: int = 17,
    min_ncc: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate forward patches directly when reverse LK hits local minima."""
    count = len(p0)
    valid = np.zeros(count, dtype=bool)
    errors = np.full(count, np.inf, dtype=np.float32)
    if count == 0:
        return valid, errors
    prev_f = _to_gray_float(prev_gray)
    cur_f = _to_gray_float(cur_gray)
    if prev_f.shape != cur_f.shape or prev_f.ndim != 2:
        return valid, errors
    h, w = prev_f.shape[:2]
    pad = patch_size // 2
    prev_pad = cv2.copyMakeBorder(
        prev_f, pad, pad, pad, pad, cv2.BORDER_REFLECT_101
    )
    cur_pad = cv2.copyMakeBorder(
        cur_f, pad, pad, pad, pad, cv2.BORDER_REFLECT_101
    )
    hann = cv2.createHanningWindow((patch_size, patch_size), cv2.CV_32F)
    for i in range(count):
        a_pt = p0[i]
        b_pt = p1[i]
        if not (
            np.all(np.isfinite(a_pt)) and np.all(np.isfinite(b_pt))
        ):
            continue
        ax, ay = float(a_pt[0]), float(a_pt[1])
        bx, by = float(b_pt[0]), float(b_pt[1])
        if not (0.0 <= ax < w and 0.0 <= ay < h and 0.0 <= bx < w and 0.0 <= by < h):
            continue
        patch_a = cv2.getRectSubPix(
            prev_pad, (patch_size, patch_size), (ax + pad, ay + pad)
        ).reshape(-1).astype(np.float32)
        patch_b = cv2.getRectSubPix(
            cur_pad, (patch_size, patch_size), (bx + pad, by + pad)
        ).reshape(-1).astype(np.float32)
        patch_a -= float(patch_a.mean())
        patch_b -= float(patch_b.mean())
        denom = float(
            np.linalg.norm(patch_a) * np.linalg.norm(patch_b)
        )
        if denom <= 1e-6:
            continue
        ncc = float(np.dot(patch_a, patch_b) / denom)
        if ncc < min_ncc:
            continue
        try:
            (dx, dy), _ = cv2.phaseCorrelate(
                patch_a.reshape(patch_size, patch_size),
                patch_b.reshape(patch_size, patch_size),
                hann,
            )
        except cv2.error:
            continue
        residual = float(np.hypot(dx, dy))
        if np.isfinite(residual) and residual <= cutoff:
            valid[i] = True
            errors[i] = residual
    return valid, errors
