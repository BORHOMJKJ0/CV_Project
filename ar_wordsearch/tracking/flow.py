"""Lucas–Kanade tracking with RANSAC homography and quality gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ..config import TrackingConfig
from ..extras import fb as fb_extra
from ..grid.geometry import (
    canonical_corners,
    is_convex,
    order_quad,
    project_points,
)
from ..types import Grid, Pose, Visibility


@dataclass(frozen=True)
class Tracks:
    points_f: np.ndarray
    anchors_b: np.ndarray
    age: int = 0

    @property
    def size(self) -> int:
        return int(len(self.points_f))


def _board_area(grid: Grid) -> float:
    w, h = grid.width, grid.height
    return float(w * h)


def seed(
    gray: np.ndarray,
    grid: Grid,
    config: TrackingConfig | None = None,
    visibility: Optional[Visibility] = None,
) -> Tracks:
    config = config or TrackingConfig()
    h, w = gray.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.round(grid.corners).astype(np.int32)
    cv2.fillConvexPoly(mask, pts, 255)
    if visibility is not None and visibility.mask.size:
        # Warp the board-space occlusion mask into frame coordinates through G
        # and exclude hidden pixels from feature selection.
        hidden = cv2.warpPerspective(
            visibility.mask,
            grid.G,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        mask[hidden > 0] = 0
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=config.max_corners,
        qualityLevel=config.quality_level,
        minDistance=config.min_distance,
        mask=mask,
        blockSize=config.block_size,
        useHarrisDetector=False,
    )
    if corners is None or len(corners) == 0:
        return Tracks(np.empty((0, 2), np.float32), np.empty((0, 2), np.float64))
    points_f = corners.reshape(-1, 2).astype(np.float32)
    anchors_b = project_points(grid.H, points_f)
    valid = np.all(np.isfinite(anchors_b), axis=1)
    points_f = points_f[valid]
    anchors_b = anchors_b[valid].astype(np.float64)
    # Spread anchors over a 4x4 board tile grid so a hand on one side cannot
    # supply a tight cluster that drives the pose.
    tile_rows = max(1, min(4, grid.rows))
    tile_cols = max(1, min(4, grid.cols))
    assignments: dict[tuple[int, int], list[int]] = {}
    for i, (bx, by) in enumerate(anchors_b):
        c = int(np.clip(bx / max(1.0, grid.width) * tile_cols, 0, tile_cols - 1))
        r = int(np.clip(by / max(1.0, grid.height) * tile_rows, 0, tile_rows - 1))
        assignments.setdefault((r, c), []).append(i)
    selected: list[int] = []
    for indices in assignments.values():
        selected.extend(indices[:15])
    selected = sorted(selected)
    return Tracks(points_f[selected], anchors_b[selected].astype(np.float64))


def _quad_from_G(grid: Grid, G: np.ndarray, prior: Optional[np.ndarray] = None) -> np.ndarray:
    corners_b = canonical_corners(grid.rows, grid.cols, grid.pitch)
    quad = project_points(G, corners_b)
    return order_quad(quad, prior)


def _quad_area(quad: np.ndarray) -> float:
    x = quad[:, 0]
    y = quad[:, 1]
    return abs(0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def advance(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    tracks: Tracks,
    grid: Grid,
    config: TrackingConfig | None = None,
    *,
    prior_quad: Optional[np.ndarray] = None,
    use_fb: bool = False,
) -> tuple[Tracks, Pose]:
    config = config or TrackingConfig()
    if tracks.size < 4:
        return tracks, Pose(None, None, valid=False, reason="too few track points")
    p0 = tracks.points_f.reshape(-1, 1, 2).astype(np.float32)
    p1, status, err = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        cur_gray,
        p0,
        None,
        winSize=(config.lk_win, config.lk_win),
        maxLevel=config.lk_levels,
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            config.lk_iterations,
            config.lk_epsilon,
        ),
        flags=0,
        minEigThreshold=config.lk_min_eig,
    )
    if p1 is None or status is None:
        return tracks, Pose(None, None, valid=False, reason="optical flow failed")
    status = status.reshape(-1).astype(bool)
    err = err.reshape(-1) if err is not None else np.zeros(len(status), dtype=np.float32)
    h, w = cur_gray.shape[:2]
    finite = np.all(np.isfinite(p1.reshape(-1, 2)), axis=1)
    inside = (
        (p1[:, 0, 0] >= 0)
        & (p1[:, 0, 0] < w)
        & (p1[:, 0, 1] >= 0)
        & (p1[:, 0, 1] < h)
    )
    good = status & finite & inside & (err <= config.lk_max_patch_error)
    if use_fb and int(np.count_nonzero(good)) >= config.min_inliers:
        q = np.asarray(prior_quad if prior_quad is not None else grid.corners, dtype=np.float64)
        pitch_px = float(
            (
                (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2.0 / max(1, grid.cols)
                + (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2.0 / max(1, grid.rows)
            )
            / 2.0
        )
        fb_valid, _ = fb_extra.consistent(
            prev_gray, cur_gray, tracks.points_f, p1.reshape(-1, 2), good, pitch_px
        )
        good = good & fb_valid
    if int(np.count_nonzero(good)) < config.min_inliers:
        return tracks, Pose(None, None, valid=False, reason="not enough surviving points")
    src = tracks.anchors_b[good].astype(np.float32)
    dst = p1[good, 0, :].astype(np.float32)
    H, inlier_mask = cv2.findHomography(
        src,
        dst,
        cv2.RANSAC,
        config.ransac_threshold,
        maxIters=config.ransac_iters,
        confidence=config.ransac_confidence,
    )
    if H is None or inlier_mask is None:
        return tracks, Pose(None, None, valid=False, reason="homography failed")
    inliers = inlier_mask.reshape(-1).astype(bool)
    count = int(np.count_nonzero(inliers))
    ratio = count / max(1, len(inliers))
    if count < config.min_inliers or ratio < config.min_inlier_ratio:
        return tracks, Pose(None, None, valid=False, reason="RANSAC inlier gate")
    # Reprojection residual in original pixels.
    src_h = np.concatenate([src[inliers], np.ones((count, 1), np.float32)], axis=1)
    projected = src_h @ H.T
    if np.any(np.abs(projected[:, 2]) < 1e-8):
        return tracks, Pose(None, None, valid=False, reason="invalid projective denominator")
    projected = projected[:, :2] / projected[:, 2:3]
    residual = np.linalg.norm(projected - dst[inliers], axis=1)
    median = float(np.median(residual)) if residual.size else float("inf")
    if not np.isfinite(median) or median > config.max_median_residual:
        return tracks, Pose(None, None, valid=False, reason="reprojection residual gate")
    # Spatial spread: inliers must cover at least three board quadrants and a
    # useful hull fraction.  A tight cluster on a pen must not define the pose.
    anchor_in = tracks.anchors_b[good][inliers]
    nx = np.clip(anchor_in[:, 0] / max(1.0, grid.width), 0.0, 0.999999)
    ny = np.clip(anchor_in[:, 1] / max(1.0, grid.height), 0.0, 0.999999)
    quadrants = {(int(x >= 0.5), int(y >= 0.5)) for x, y in zip(nx, ny)}
    if len(quadrants) < config.min_inlier_quadrants:
        return tracks, Pose(None, None, valid=False, reason="inliers in fewer than three quadrants")
    hull = cv2.convexHull(anchor_in.astype(np.float32))
    hull_area = abs(float(cv2.contourArea(hull)))
    board_area = _board_area(grid)
    if board_area <= 0 or hull_area / board_area < config.min_hull_fraction:
        return tracks, Pose(None, None, valid=False, reason="inlier hull too small")
    try:
        G = H.astype(np.float64)  # findHomography estimated B -> current F
    except Exception:
        return tracks, Pose(None, None, valid=False, reason="invalid homography")
    if not np.all(np.isfinite(G)):
        return tracks, Pose(None, None, valid=False, reason="non-finite homography")
    quad = _quad_from_G(grid, G, prior_quad)
    if not is_convex(quad) or _quad_area(quad) <= 1.0:
        return tracks, Pose(None, None, valid=False, reason="invalid pose quad")
    if prior_quad is not None:
        prev_area = _quad_area(np.asarray(prior_quad, dtype=np.float64))
        if prev_area > 1.0:
            ratio_area = _quad_area(quad) / prev_area
            if not (0.55 <= ratio_area <= 1.8):
                return tracks, Pose(None, None, valid=False, reason="implausible area change")
    kept = inliers
    new_tracks = Tracks(
        points_f=dst[kept].astype(np.float32),
        anchors_b=src[kept].astype(np.float64),
        age=tracks.age + 1,
    )
    return new_tracks, Pose(
        G=G,
        quad=quad,
        inliers=count,
        ratio=ratio,
        median_px=median,
        valid=True,
        reason="",
    )


def replenish(
    gray: np.ndarray,
    grid: Grid,
    pose: Pose,
    tracks: Tracks,
    config: TrackingConfig | None = None,
    visibility: Optional[Visibility] = None,
) -> Tracks:
    config = config or TrackingConfig()
    if not pose.valid or pose.G is None:
        return tracks
    fresh = seed(gray, grid, config, visibility)
    if fresh.size == 0:
        return tracks
    H = np.linalg.inv(pose.G)
    fresh_anchors = project_points(H, fresh.points_f)
    valid = np.all(np.isfinite(fresh_anchors), axis=1)
    fresh_points = fresh.points_f[valid]
    fresh_anchors = fresh_anchors[valid].astype(np.float64)
    combined_points = np.concatenate([tracks.points_f, fresh_points], axis=0)
    combined_anchors = np.concatenate([tracks.anchors_b, fresh_anchors], axis=0)
    # Keep existing reliable anchors and add fresh ones up to the configured
    # cap, with a minimum separation in B coordinates.
    keep: list[int] = []
    min_dist = max(2.0, 0.10 * config.min_distance)
    all_anchors = combined_anchors
    for i in range(len(combined_points)):
        if len(keep) >= config.max_corners:
            break
        if all(
            np.linalg.norm(all_anchors[i] - all_anchors[j]) >= min_dist for j in keep
        ):
            keep.append(i)
    return Tracks(
        points_f=combined_points[keep].astype(np.float32),
        anchors_b=combined_anchors[keep].astype(np.float64),
        age=tracks.age,
    )
