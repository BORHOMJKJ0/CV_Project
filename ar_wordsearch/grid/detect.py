"""Grid-frame candidate generation, scoring and selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import cv2
import numpy as np

from ..config import GridConfig, PreprocessConfig
from ..preprocess import denoise, ink_mask
from ..types import Grid, NoGrid, Prep
from .geometry import (
    compute_homography,
    interior_angles_deg,
    is_convex,
    order_quad,
    refine_corners,
    refine_frame_lines,
    round_trip_error,
    signed_area,
    warp_board,
)
from .profiles import CountResult, infer_counts


@dataclass(frozen=True)
class Proposal:
    quad: Quad
    rows: int
    cols: int
    score: float
    border_support: float
    axis_score: float
    occupancy: float
    centered: float
    count: CountResult


def _quad_dedup_key(quad: Quad) -> tuple[float, ...]:
    return tuple(np.round(np.asarray(quad, dtype=np.float64).reshape(-1), 3))


def _quad_distance(a: Quad, b: Quad) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    best = float("inf")
    for shift in range(4):
        best = min(best, float(np.mean(np.linalg.norm(a - np.roll(b, -shift, axis=0), axis=1))))
    return best


def _add_candidate(
    candidates: list[Quad], quad: Quad, config: GridConfig, preview_shape: tuple[int, int]
) -> None:
    quad = order_quad(quad)
    if not is_convex(quad):
        return
    area = abs(signed_area(quad))
    h, w = preview_shape
    area_fraction = area / float(h * w)
    if not (config.min_area_fraction <= area_fraction <= config.max_area_fraction):
        return
    sides = [float(np.linalg.norm(quad[(i + 1) % 4] - quad[i])) for i in range(4)]
    if min(sides) < config.min_preview_edge:
        return
    angles = interior_angles_deg(quad)
    if np.any(angles < config.min_angle_deg) or np.any(angles > config.max_angle_deg):
        return
    margin = 1.0
    if (
        np.any(quad[:, 0] < margin)
        or np.any(quad[:, 0] > w - 1 - margin)
        or np.any(quad[:, 1] < margin)
        or np.any(quad[:, 1] > h - 1 - margin)
    ):
        return
    for existing in candidates:
        if _quad_distance(quad, existing) <= max(3.0, 0.005 * float(np.mean(sides))):
            return
    candidates.append(quad)


def candidate_quads(
    small: np.ndarray,
    config: GridConfig,
    preprocess: PreprocessConfig | None = None,
) -> list[Quad]:
    """Return deduplicated convex four-corner candidates from both masks."""
    pcfg = preprocess or PreprocessConfig()
    gray = denoise(small, pcfg)
    masks: list[np.ndarray] = []
    adaptive = ink_mask(gray, pcfg, method="adaptive")
    masks.append(adaptive)
    edges = cv2.Canny(
        gray, config.canny_low, config.canny_high, apertureSize=3, L2gradient=True
    )
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    masks.append(edges)

    candidates: list[Quad] = []
    for mask in masks:
        contours, _ = cv2.findContours(
            mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            peri = cv2.arcLength(contour, True)
            if peri <= 0:
                continue
            for epsilon in config.approx_epsilons:
                approx = cv2.approxPolyDP(contour, epsilon * peri, True)
                if len(approx) != 4:
                    continue
                _add_candidate(
                    candidates,
                    approx.reshape(4, 2).astype(np.float64),
                    config,
                    small.shape[:2],
                )
    # Also test the four corners of a slightly padded image region; this helps
    # when the frame touches a preview edge and is clipped by the contour mask.
    h, w = small.shape[:2]
    _add_candidate(
        candidates,
        np.array([[1, 1], [w - 2, 1], [w - 2, h - 2], [1, h - 2]], dtype=np.float64),
        config,
        (h, w),
    )
    return candidates


def _score_candidate(
    small: np.ndarray,
    quad: Quad,
    config: GridConfig,
    preprocess: PreprocessConfig,
    use_pitch: bool = False,
) -> Optional[Proposal]:
    dst = np.array(
        [[0, 0], [config.candidate_warp - 1, 0],
         [config.candidate_warp - 1, config.candidate_warp - 1],
         [0, config.candidate_warp - 1]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(
        np.asarray(quad, dtype=np.float32), dst
    )
    if not np.all(np.isfinite(H)):
        return None
    warped = cv2.warpPerspective(
        small,
        H,
        (config.candidate_warp, config.candidate_warp),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    warped = cv2.GaussianBlur(warped, (3, 3), 0.8)
    mask = ink_mask(warped, preprocess, method="adaptive")
    count = infer_counts(mask, config, use_pitch=use_pitch, gray=warped)
    if count is None:
        return None
    supports = count.trim.support
    # A valid frame should be dense on at least three sides, with a weak
    # fourth tolerated for a distant or slightly clipped sheet.
    strong = sum(1 for s in supports if s >= config.border_support_threshold)
    weak = sum(1 for s in supports if s >= config.border_support_weak)
    if strong < 3 and weak < 4:
        return None
    border = float(np.mean(supports))
    axis = float((count.axis_x + count.axis_y) / 2.0)
    score = (
        0.20 * border
        + 0.30 * axis
        + 0.35 * count.occupancy
        + 0.15 * count.centered
    )
    if score < config.score_threshold:
        return None
    return Proposal(
        quad=quad,
        rows=count.rows,
        cols=count.cols,
        score=float(score),
        border_support=border,
        axis_score=axis,
        occupancy=float(count.occupancy),
        centered=float(count.centered),
        count=count,
    )


def _inner_quad_from_trim(quad: Quad, trim, size: int) -> Quad:
    """Map the trimmed frame interior back from candidate-warp coordinates."""
    x0, y0, x1, y1 = trim.x0, trim.y0, trim.x1, trim.y1
    if x1 - x0 < 16 or y1 - y0 < 16:
        return quad
    if x0 <= 0 and y0 <= 0 and x1 >= size and y1 >= size:
        return quad
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(np.asarray(quad, dtype=np.float32), dst)
    if not np.all(np.isfinite(H)):
        return quad
    inv = np.linalg.inv(H)
    inner = np.array(
        [[x0, y0], [x1 - 1, y0], [x1 - 1, y1 - 1], [x0, y1 - 1]],
        dtype=np.float64,
    )
    hom = np.concatenate([inner, np.ones((4, 1))], axis=1) @ inv.T
    if np.any(np.abs(hom[:, 2]) < 1e-8):
        return quad
    return order_quad(hom[:, :2] / hom[:, 2:3])


def _refine_proposal(
    prep: Prep,
    proposal: Proposal,
    config: GridConfig,
    preprocess: PreprocessConfig,
    use_pitch: bool = False,
) -> Optional[Grid]:
    # Trim the black frame before mapping the candidate to full resolution.
    # Using the outer frame edge as the final board boundary would shift every
    # cell centre inward by the frame thickness.
    inner_preview = _inner_quad_from_trim(
        proposal.quad, proposal.count.trim, config.candidate_warp
    )
    inv_s = np.linalg.inv(prep.S)
    pts = np.concatenate(
        [inner_preview, np.ones((4, 1), dtype=np.float64)], axis=1
    ) @ inv_s.T
    full_quad = order_quad(pts[:, :2])
    if config.subpixel_enabled:
        refined = refine_corners(prep.gray, full_quad, min_half_window=3)
        if refined is None:
            refined = full_quad
    else:
        refined = full_quad
    refined = order_quad(refined, full_quad)
    try:
        lined = refine_frame_lines(
            prep.gray,
            refined,
            search_radius=config.frame_edge_search_px,
            samples=config.frame_edge_samples,
            inlier_px=config.frame_edge_inlier_px,
            min_inliers=config.frame_edge_min_inliers,
        )
    except (cv2.error, ValueError, IndexError, np.linalg.LinAlgError):
        lined = None
    if lined is not None:
        refined = order_quad(lined, refined)

    # Re-infer dimensions on a clean 512-pixel warp of the refined quad.
    dst = np.array(
        [[0, 0], [config.refine_warp - 1, 0],
         [config.refine_warp - 1, config.refine_warp - 1],
         [0, config.refine_warp - 1]],
        dtype=np.float32,
    )
    H_probe = cv2.getPerspectiveTransform(
        refined.astype(np.float32), dst
    )
    if not np.all(np.isfinite(H_probe)):
        return None
    warped = cv2.warpPerspective(
        prep.gray,
        H_probe,
        (config.refine_warp, config.refine_warp),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    warped = cv2.GaussianBlur(warped, (3, 3), 0.8)
    mask = ink_mask(warped, preprocess, method="adaptive")
    count = infer_counts(mask, config, use_pitch=use_pitch, gray=warped)
    rows, cols = proposal.rows, proposal.cols
    if count is not None:
        rows, cols = count.rows, count.cols
        # The subpixel step can drift from an inner frame edge to the stronger
        # outer edge. Re-apply the trim on the refined probe and map the
        # interior back to F before computing the final homography.
        trimmed = _inner_quad_from_trim(
            refined, count.trim, config.refine_warp
        )
        if not np.allclose(trimmed, refined, atol=0.5):
            refined = order_quad(trimmed, refined)
    if not (config.count_min <= rows <= config.count_max):
        return None
    if not (config.count_min <= cols <= config.count_max):
        return None

    # Recompute the outer measure after a second border trim on the refined
    # probe.  The final homography maps the refined outer quad to canonical
    # half-pixel board edges.
    try:
        H, G = compute_homography(refined, rows, cols, config.pitch)
    except ValueError:
        return None
    if round_trip_error(H, G, refined) > 0.05:
        return None
    if not is_convex(refined):
        return None
    return Grid(
        rows=rows,
        cols=cols,
        pitch=config.pitch,
        corners=refined,
        H=H,
        G=G,
        quality=proposal.score,
    )


def detect_grid(
    prep: Prep,
    config: GridConfig | None = None,
    preprocess: PreprocessConfig | None = None,
    *,
    proposals_out: Optional[list[Proposal]] = None,
    use_pitch: bool = False,
) -> Grid | NoGrid:
    """Detect the framed letter grid, returning a typed rejection on failure."""
    config = config or GridConfig()
    pcfg = preprocess or PreprocessConfig()
    quads = candidate_quads(prep.small, config, pcfg)
    if not quads:
        return NoGrid("no convex quadrilateral candidates")
    proposals: list[Proposal] = []
    for quad in quads:
        proposal = _score_candidate(prep.small, quad, config, pcfg, use_pitch)
        if proposal is not None:
            proposals.append(proposal)
    proposals.sort(key=lambda p: p.score, reverse=True)
    if proposals_out is not None:
        proposals_out.extend(proposals)
    if not proposals:
        return NoGrid(
            "no candidate passed border/profile/cell checks",
            diagnostics={"candidate_quads": len(quads)},
        )
    # Prefer a distinct sheet interior over a near-duplicate contour.
    best = proposals[0]
    rivals = [
        p
        for p in proposals[1:]
        if abs(p.score - best.score) <= config.ambiguity_threshold
        and _quad_distance(best.quad, p.quad) > 15.0
    ]
    if rivals:
        return NoGrid(
            "ambiguous grid; show one puzzle",
            diagnostics={
                "best": round(best.score, 3),
                "rival": round(rivals[0].score, 3),
                "best_dims": (best.rows, best.cols),
                "rival_dims": (rivals[0].rows, rivals[0].cols),
            },
        )
    grid = _refine_proposal(prep, best, config, pcfg, use_pitch)
    if grid is None:
        return NoGrid(
            "best candidate failed final geometry refinement",
            diagnostics={"score": best.score},
        )
    return grid
