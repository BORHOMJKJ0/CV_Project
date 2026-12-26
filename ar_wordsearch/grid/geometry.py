"""Projective geometry utilities: ordering, refinement, warping and cells."""

from __future__ import annotations

from typing import Iterable, Optional

import cv2
import numpy as np

from ..config import GridConfig
from ..types import Grid, Quad, RC


def as_quad(points: Iterable[Iterable[float]]) -> Quad:
    quad = np.asarray(list(points), dtype=np.float64)
    if quad.shape != (4, 2):
        raise ValueError(f"expected 4 points, got shape {quad.shape}")
    return quad


def signed_area(quad: Quad) -> float:
    x = quad[:, 0]
    y = quad[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def is_convex(quad: Quad, eps: float = 1e-7) -> bool:
    if quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
        return False
    signs: list[float] = []
    for i in range(4):
        a = quad[i]
        b = quad[(i + 1) % 4]
        c = quad[(i + 2) % 4]
        cross = float(
            (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        )
        signs.append(cross)
    pos = any(s > eps for s in signs)
    neg = any(s < -eps for s in signs)
    if pos and neg:
        return False
    if all(abs(s) <= eps for s in signs):
        return False
    return True


def interior_angles_deg(quad: Quad) -> np.ndarray:
    angles = np.zeros(4, dtype=np.float64)
    for i in range(4):
        a = quad[(i - 1) % 4] - quad[i]
        b = quad[(i + 1) % 4] - quad[i]
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom <= 1e-12:
            angles[i] = 0.0
        else:
            cosv = float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))
            angles[i] = float(np.degrees(np.arccos(cosv)))
    return angles


def order_quad(quad: Quad, prior: Optional[Quad] = None) -> Quad:
    """Return a cyclic TL,TR,BR,BL-like order without reflecting winding.

    The order is anchored at the lexicographically least (y, x) point on first
    acquisition.  A prior prediction selects the cyclic shift that best matches
    it, which is what keeps corner identities stable under rotation.
    """
    quad = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    if not np.all(np.isfinite(quad)):
        return quad
    center = quad.mean(axis=0)
    angles = np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0])
    ordered = quad[np.argsort(angles)]
    if signed_area(ordered) < 0:
        ordered = ordered[::-1].copy()
    if prior is None:
        # Pixel-level rounding makes the anchor stable when the top edge has
        # sub-pixel y differences between its two corners.
        anchor = min(
            range(4),
            key=lambda i: (int(round(float(ordered[i, 1]))), float(ordered[i, 0])),
        )
        ordered = np.roll(ordered, -anchor, axis=0)
        return ordered
    prior = np.asarray(prior, dtype=np.float64).reshape(4, 2)
    best_shift = 0
    best_cost = float("inf")
    for shift in range(4):
        candidate = np.roll(ordered, -shift, axis=0)
        cost = float(np.sum((candidate - prior) ** 2))
        if cost < best_cost:
            best_cost = cost
            best_shift = shift
    return np.roll(ordered, -best_shift, axis=0)


def refine_corners(
    gray: np.ndarray,
    quad: Quad,
    *,
    max_half_window: int = 9,
    min_half_window: int = 3,
) -> Optional[Quad]:
    """Subpixel-refine four image corners on a full-resolution grayscale."""
    quad = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    h, w = gray.shape[:2]
    side_lengths = [
        float(np.linalg.norm(quad[(i + 1) % 4] - quad[i])) for i in range(4)
    ]
    shortest = min(side_lengths) if side_lengths else 0.0
    if shortest < 2 * min_half_window + 3:
        return quad.astype(np.float64)
    half = int(np.clip(round(0.012 * shortest), min_half_window, max_half_window))
    if half % 2 == 0:
        half += 1
    margin = half + 2
    if (
        np.any(quad[:, 0] < margin)
        or np.any(quad[:, 0] >= w - margin)
        or np.any(quad[:, 1] < margin)
        or np.any(quad[:, 1] >= h - margin)
    ):
        return quad.astype(np.float64)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    refined = quad.reshape(-1, 1, 2).copy()
    try:
        cv2.cornerSubPix(gray, refined, (half, half), (-1, -1), criteria)
    except cv2.error:
        return None
    refined = refined.reshape(4, 2).astype(np.float64)
    if not np.all(np.isfinite(refined)):
        return None
    movement = np.linalg.norm(refined - quad.astype(np.float64), axis=1)
    if float(np.max(movement)) > max(2.0, 0.5 * shortest):
        return None
    return refined


def _sample_gray(
    gray: np.ndarray, xs: np.ndarray, ys: np.ndarray
) -> np.ndarray:
    map_x = np.asarray(xs, dtype=np.float32).reshape(1, -1)
    map_y = np.asarray(ys, dtype=np.float32).reshape(1, -1)
    sampled = cv2.remap(
        gray,
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return sampled.reshape(-1).astype(np.float64)


def _intersect_lines(
    a_point: np.ndarray,
    a_dir: np.ndarray,
    b_point: np.ndarray,
    b_dir: np.ndarray,
) -> Optional[np.ndarray]:
    cross = float(a_dir[0] * b_dir[1] - a_dir[1] * b_dir[0])
    if abs(cross) < 1e-6:
        return None
    delta = b_point - a_point
    t = float(delta[0] * b_dir[1] - delta[1] * b_dir[0]) / cross
    return a_point + t * a_dir


def refine_frame_lines(
    gray: np.ndarray,
    quad: Quad,
    *,
    search_radius: float = 12.0,
    samples: int = 17,
    inlier_px: float = 1.5,
    min_inliers: int = 8,
) -> Optional[Quad]:
    """Refine a rough inner-frame quad by fitting its four edge lines.

    Framed boards have a straight dark-frame -> bright-interior transition on
    each side.  Sampling normal profiles along a rough quad, locating the
    strongest positive gradient per profile and fitting a robust line per side
    removes the corner skew introduced by polygon contour approximation.
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    h, w = gray.shape[:2]
    rough = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    if not np.all(np.isfinite(rough)):
        return None
    centroid = rough.mean(axis=0)
    radius = float(max(2.0, search_radius))
    steps = int(round(2.0 * radius / 0.5)) + 1
    offsets = np.linspace(-radius, radius, steps)
    fractions = np.linspace(0.12, 0.88, max(3, int(samples)))
    lines: list[tuple[np.ndarray, np.ndarray]] = []
    for side in range(4):
        p0 = rough[side]
        p1 = rough[(side + 1) % 4]
        edge = p1 - p0
        length = float(np.linalg.norm(edge))
        if length < 8.0:
            return None
        tangent = edge / length
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        midpoint = 0.5 * (p0 + p1)
        if float(np.dot(centroid - midpoint, normal)) < 0.0:
            normal = -normal
        base = p0[None, :] + (fractions * length)[:, None] * tangent[None, :]
        xs = base[:, 0:1] + offsets[None, :] * normal[0]
        ys = base[:, 1:2] + offsets[None, :] * normal[1]
        profile = _sample_gray(gray_f, xs, ys).reshape(len(fractions), steps)
        gradient = profile[:, 2:] - profile[:, :-2]
        mid_offsets = offsets[1:-1]
        points: list[np.ndarray] = []
        for row in range(len(fractions)):
            g = gradient[row]
            peak = int(np.argmax(g))
            if float(g[peak]) < 12.0:
                continue
            lo = max(0, peak - 3)
            hi = min(len(g), peak + 4)
            weights = np.maximum(g[lo:hi], 0.0)
            total = float(weights.sum())
            if total <= 1e-6:
                continue
            edge_offset = float(
                np.dot(mid_offsets[lo:hi], weights) / total
            )
            if abs(edge_offset) >= radius - 0.6:
                continue
            points.append(
                base[row] + edge_offset * normal
            )
        if len(points) < max(2, int(min_inliers)):
            return None
        pts = np.asarray(points, dtype=np.float64)
        keep = np.ones(len(pts), dtype=bool)
        line_point = p0
        line_dir = tangent
        for _ in range(3):
            active = pts[keep]
            if len(active) < max(2, int(min_inliers)):
                return None
            mean = active.mean(axis=0)
            centered = active - mean
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            direction = vt[0]
            if float(np.dot(direction, tangent)) < 0.0:
                direction = -direction
            residuals = np.abs(
                centered[:, 0] * direction[1] - centered[:, 1] * direction[0]
            )
            new_keep = np.zeros(len(pts), dtype=bool)
            new_keep[keep] = residuals <= float(inlier_px)
            if int(new_keep.sum()) < max(2, int(min_inliers)):
                return None
            line_point, line_dir = mean, direction
            if np.array_equal(new_keep, keep):
                break
            keep = new_keep
        if float(np.dot(line_dir, tangent)) < 0.85:
            return None
        lines.append((line_point, line_dir))
    corners: list[np.ndarray] = []
    for corner_index, (left, right) in enumerate(
        ((3, 0), (0, 1), (1, 2), (2, 3))
    ):
        a = lines[left]
        b = lines[right]
        intersection = _intersect_lines(a[0], a[1], b[0], b[1])
        if intersection is None or not np.all(np.isfinite(intersection)):
            return None
        if (
            intersection[0] < -1.0
            or intersection[0] > w + 1.0
            or intersection[1] < -1.0
            or intersection[1] > h + 1.0
        ):
            return None
        corners.append(intersection)
    refined = np.asarray(corners, dtype=np.float64)
    if not is_convex(refined):
        return None
    old_area = abs(signed_area(rough))
    new_area = abs(signed_area(refined))
    if old_area <= 1.0 or not (0.80 <= new_area / old_area <= 1.25):
        return None
    # Reject implausibly large jumps; a bad edge fit should fall back to the
    # existing corner estimate, not corrupt the grid.
    movement = float(np.linalg.norm(refined - rough, axis=1).max())
    if movement > max(8.0, 2.5 * float(search_radius)):
        return None
    return order_quad(refined, rough)


def canonical_corners(rows: int, cols: int, pitch: int) -> Quad:
    w = cols * pitch
    h = rows * pitch
    return np.array(
        [[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]],
        dtype=np.float64,
    )


def compute_homography(quad: Quad, rows: int, cols: int, pitch: int) -> tuple[np.ndarray, np.ndarray]:
    dst = canonical_corners(rows, cols, pitch)
    H = cv2.getPerspectiveTransform(
        np.asarray(quad, dtype=np.float32), dst.astype(np.float32)
    )
    if not np.all(np.isfinite(H)):
        raise ValueError("non-finite homography")
    if abs(float(np.linalg.det(H))) < 1e-12:
        raise ValueError("singular homography")
    G = np.linalg.inv(H)
    if not np.all(np.isfinite(G)):
        raise ValueError("non-finite inverse homography")
    return H.astype(np.float64), G.astype(np.float64)


def warp_board(
    gray: np.ndarray,
    H: np.ndarray,
    rows: int,
    cols: int,
    pitch: int,
    *,
    border: int = 255,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    return cv2.warpPerspective(
        gray,
        H,
        (cols * pitch, rows * pitch),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def project_points(G: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    hom = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ G.T
    w = hom[:, 2:3]
    valid = np.abs(w) > 1e-8
    out = np.full((len(pts), 2), np.nan, dtype=np.float64)
    out[valid[:, 0]] = hom[valid[:, 0], :2] / w[valid[:, 0]]
    return out


def cell_centers(rows: int, cols: int, pitch: int) -> np.ndarray:
    centers = np.empty((rows * cols, 2), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            centers[r * cols + c] = ((c + 0.5) * pitch - 0.5, (r + 0.5) * pitch - 0.5)
    return centers


def polygon_mask(shape: tuple[int, int], quad: Quad, *, shrink: float = 0.0) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    pts = np.asarray(quad, dtype=np.float64)
    if shrink > 0:
        center = pts.mean(axis=0)
        pts = center + (pts - center) * (1.0 - shrink / max(1.0, np.linalg.norm(pts - center, axis=1).mean()))
    cv2.fillConvexPoly(mask, np.round(pts).astype(np.int32), 255)
    return mask


def round_trip_error(H: np.ndarray, G: np.ndarray, quad: Quad) -> float:
    pts = np.asarray(quad, dtype=np.float64)
    hom = np.concatenate([pts, np.ones((4, 1))], axis=1) @ H.T
    back = np.concatenate([hom[:, :2] / hom[:, 2:3], np.ones((4, 1))], axis=1) @ G.T
    projected = back[:, :2] / back[:, 2:3]
    return float(np.max(np.linalg.norm(projected - pts, axis=1)))


def make_grid(
    quad: Quad,
    rows: int,
    cols: int,
    pitch: int,
    quality: float,
) -> Grid:
    H, G = compute_homography(quad, rows, cols, pitch)
    return Grid(rows=rows, cols=cols, pitch=pitch, corners=quad, H=H, G=G, quality=quality)


def rc_from_flat(index: int, cols: int) -> RC:
    return divmod(index, cols)
