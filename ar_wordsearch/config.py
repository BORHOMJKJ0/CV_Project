"""Typed configuration for the AR word-search solver.

Every tunable threshold lives here.  Task modules must not contain magic
numbers that affect correctness or performance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional

import numpy as np


@dataclass(frozen=True)
class SourceConfig:
    source: str = "0"
    mirror: bool = False
    # Clockwise rotation applied to every incoming frame before mirroring.
    rotate: int = 0
    target_width: int = 1280
    target_height: int = 720
    preview_max_side: int = 640
    camera_fps: int = 30
    camera_retries: int = 3
    camera_retry_delay_ms: int = 50
    reopen_attempts: int = 2
    reopen_delay_ms: int = 500
    stream_open_timeout_ms: int = 5000
    stream_read_timeout_ms: int = 5000
    # Detection/reading can take longer than one camera interval on a phone
    # stream; a smaller value causes LOCK/READ -> LOST loops on slower PCs.
    max_gap_ms: int = 1500


@dataclass(frozen=True)
class PreprocessConfig:
    preview_max_side: int = 640
    gaussian_ksize: int = 3
    gaussian_sigma: float = 0.8
    median_ksize: int = 3
    bilateral_d: int = 5
    bilateral_sigma_color: float = 35.0
    bilateral_sigma_space: float = 3.0
    adaptive_block: int = 31
    adaptive_c: float = 7.0
    threshold_method: Literal["otsu", "adaptive"] = "adaptive"
    denoise_method: Literal["none", "gaussian", "median", "bilateral"] = "gaussian"


@dataclass(frozen=True)
class GridConfig:
    preview_max_side: int = 640
    candidate_warp: int = 384
    refine_warp: int = 512
    pitch: int = 48
    min_area_fraction: float = 0.02
    max_area_fraction: float = 0.98
    min_preview_edge: float = 40.0
    min_angle_deg: float = 20.0
    max_angle_deg: float = 160.0
    approx_epsilons: tuple[float, ...] = (0.015, 0.025, 0.04)
    canny_low: int = 50
    canny_high: int = 150
    border_support_threshold: float = 0.65
    border_support_weak: float = 0.45
    score_threshold: float = 0.67
    ambiguity_threshold: float = 0.025
    count_min: int = 8
    count_max: int = 16
    count_probe_min: int = 4
    count_probe_max: int = 32
    count_probe_margin: float = 0.02
    min_occupancy: float = 0.78
    min_centered: float = 0.65
    min_axis_score: float = 0.35
    profile_smooth_sigma: float = 1.5
    # Printed cell lines (rules).  Spans/coverage are fractions of the board.
    rule_min_span: float = 0.15
    rule_min_coverage: float = 0.50
    rule_min_quality: float = 0.70
    rule_position_tolerance: float = 0.12
    rule_bridge_px: int = 5
    # Lines are often printed much fainter than letters.
    rule_threshold_c: float = 2.5
    rule_band: float = 0.14
    subpixel_enabled: bool = True
    frame_edge_search_px: float = 12.0
    frame_edge_samples: int = 17
    frame_edge_inlier_px: float = 1.5
    frame_edge_min_inliers: int = 8


@dataclass(frozen=True)
class ReaderConfig:
    template_size: int = 32
    glyph_size: int = 26
    template_canvas: int = 128
    template_cap_height: int = 80
    template_threshold: int = 127
    font_names: tuple[str, ...] = ("SIMPLEX", "DUPLEX", "COMPLEX", "TRIPLEX")
    thicknesses: tuple[int, ...] = (4, 8)
    cell_inset: int = 3
    min_component_area_ratio: float = 0.003
    min_component_height_ratio: float = 0.18
    max_component_height_ratio: float = 0.96
    main_component_penalty: float = 4.0
    fragment_distance_ratio: float = 0.07
    min_ink_ratio: float = 0.008
    max_ink_ratio: float = 0.55
    unknown_score: float = 0.45
    low_confidence: float = 0.72
    low_gap: float = 0.07
    blur_fallback: bool = True
    blur_fallback_sigma: float = 0.8
    blur_fallback_focus: float = 150.0
    blur_sharpen_sigma: float = 1.5
    blur_sharpen_amount: float = 2.5
    shape_penalty_gap: float = 0.08
    holes_penalty: float = 0.04
    aspect_penalty: float = 0.03
    tail_penalty: float = 0.02
    foot_penalty: float = 0.02
    board_min_valid_fraction: float = 0.70
    board_min_plausible_fraction: float = 0.70
    board_min_mean_confidence: float = 0.52
    glyph_min_height: float = 0.42
    glyph_min_ink_ratio: float = 0.03
    arabic_dot_penalty: float = 0.15
    arabic_body_weight: float = 0.05


@dataclass(frozen=True)
class SearchConfig:
    min_word_length: int = 1
    max_word_length: int = 64
    tolerant_one_edit_min_length: int = 4
    tolerant_two_edit_min_length: int = 6
    tolerant_max_edits: int = 2
    tolerant_min_alt_score: float = 0.55
    tolerant_max_loss: float = 0.08
    tolerant_min_exact_positions: int = 3
    tolerant_min_mean_similarity: float = 0.68
    tolerant_max_total_loss_two: float = 0.11
    tolerant_rank3_penalty: float = 0.02
    tolerant_edit_penalty: float = 0.05
    tolerant_path_margin: float = 0.035
    require_live_evidence: bool = True
    # Bounded default avoids hanging on pathological repetitive boards; set 0
    # to disable the limit (unbounded exhaustive). Exceeding the budget aborts
    # cooperatively and marks affected results INCOMPLETE, never ABSENT.
    free_time_budget_ms: float = 1000.0


@dataclass(frozen=True)
class TrackingConfig:
    max_corners: int = 240
    quality_level: float = 0.01
    min_distance: float = 7.0
    block_size: int = 5
    lk_win: int = 21
    lk_levels: int = 3
    lk_iterations: int = 30
    lk_epsilon: float = 0.01
    lk_min_eig: float = 1e-4
    lk_max_patch_error: float = 25.0
    ransac_threshold: float = 3.0
    ransac_iters: int = 2000
    ransac_confidence: float = 0.995
    min_inliers: int = 12
    min_inlier_ratio: float = 0.55
    min_inlier_quadrants: int = 3
    min_hull_fraction: float = 0.15
    max_median_residual: float = 2.0
    replenish_below: int = 80
    stabilize_frames: int = 3
    # Steady LOCK/READ frames blocked only by disagreement with the lock
    # reference before that reference is considered stale and recaptured.
    reference_refresh_frames: int = 12
    stable_displacement_pitch: float = 0.06
    stable_area_change: float = 0.02
    min_focus: float = 100.0
    min_visible_fraction: float = 0.90
    min_votes: int = 3
    max_votes: int = 7
    min_vote_support: float = 0.60
    max_unknown_fraction: float = 0.10
    identity_check_every: int = 5
    identity_mismatch: float = 0.55
    identity_cell_fraction: float = 0.40
    identity_quadrants: int = 3
    identity_confirmations: int = 2
    occlusion_diff: float = 35.0
    occlusion_diff_bright: float = 25.0
    occlusion_min_area_ratio: float = 0.15
    occlusion_clear_ratio: float = 0.08
    occlusion_clear_frames: int = 2
    occluder_min_area: float = 0.025
    occluder_blob_area: float = 0.60
    occluder_pen_length: float = 0.7
    occluder_pen_width: float = 0.25
    occluder_cell_ink: float = 0.015
    occluder_lost_ink_ratio: float = 0.35
    occluder_min_region_cells: int = 2
    full_detection_interval: int = 3


@dataclass(frozen=True)
class RenderConfig:
    pitch: int = 48
    thickness_ratio: float = 0.625
    opacity: float = 0.50
    supersample: int = 2
    pose_tau: float = 0.045
    fast_displacement_pitch: float = 0.20
    fast_alpha: float = 0.90
    occlusion_dilate_px: int = 2
    debug: bool = False
    palette_rgb: tuple[tuple[int, int, int], ...] = (
        (231, 76, 60),
        (46, 134, 222),
        (39, 174, 96),
        (243, 156, 18),
        (142, 68, 173),
        (22, 160, 133),
        (232, 67, 147),
        (141, 110, 43),
        (0, 130, 160),
        (182, 85, 25),
    )


@dataclass(frozen=True)
class AppConfig:
    source: SourceConfig = field(default_factory=SourceConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    reader: ReaderConfig = field(default_factory=ReaderConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    words_path: str = "words.txt"
    bank_path: str = "assets/en/bank.npz"
    language: Literal["en", "ar"] = "en"
    mode: Literal["straight", "free"] = "straight"
    debug: bool = False
    benchmark: bool = False
    display: bool = True
    out_dir: str = "evidence"
    extras: tuple[str, ...] = ()
    target_fps: float = 15.0
    # Keep the last successful overlay while the camera is nearly stationary.
    hold_last_result: bool = True
    hold_motion_threshold: float = 15.0
    hold_max_frames: int = 30
    hold_content_diff: float = 25.0
    hold_content_min_pixels: int = 12
    # Live sessions can finish orientation resolution/search/layer creation on
    # a worker thread so the camera/tracking loop keeps consuming consecutive
    # frames instead of stalling for the heaviest read frame.
    async_finalize: bool = False

    def as_dict(self) -> dict:
        raw = asdict(self)
        raw["render"]["palette_rgb"] = [list(c) for c in self.render.palette_rgb]
        return raw


def bgr_palette(config: RenderConfig) -> tuple[tuple[int, int, int], ...]:
    """Return the palette in OpenCV BGR order."""
    return tuple((b, g, r) for r, g, b in config.palette_rgb)


def odd_clamp(value: float, low: int = 15, high: int = 101) -> int:
    """Round to the nearest odd integer inside [low, high]."""
    value = int(round(value))
    value = max(low, min(high, value))
    if value % 2 == 0:
        value += 1 if value < high else -1
    return value
