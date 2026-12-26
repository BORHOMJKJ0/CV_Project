"""Session orchestration: detection, tracking, voting, search and caching."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

import numpy as np

from ..config import AppConfig
from ..extras import focus as focus_extra
from ..extras.chamfer import bank_templates as chamfer_bank_templates
from ..extras.euro import CornerFilter
from ..grid.cells import build_cells
from ..grid.detect import detect_grid
from ..grid.geometry import is_convex, warp_board
from ..metrics import now_ns
from ..reader.board import observe_board
from ..reader.plausibility import board_plausibility
from ..reader.orientation import (
    choose_orientation,
    evaluate_orientations,
    rotate_grid,
    rotate_image,
    rotate_reads,
)
from ..reader.templates import Bank
from ..render.layer import make_layer
from ..render.pose import quad_to_G, stabilize
from ..search.straight import solve_exact
from ..search.free import solve_free
from ..search.tolerant import retry
from ..types import (
    Board,
    Grid,
    NoGrid,
    Orientation,
    Pose,
    Quality,
    Query,
    Result,
    Scene,
    State,
    Status,
    Visibility,
)
from . import flow, identity, quality, state, visibility, vote


def _make_layer_key(
    epoch: int,
    board: Optional[Board],
    results: Sequence[Result],
    selected: dict[int, int],
) -> tuple:
    result_key = tuple(
        (
            r.query.id,
            r.status.value,
            tuple(tuple(p.cells) for p in r.paths),
        )
        for r in results
    )
    return (
        epoch,
        board.grid.rows if board else 0,
        board.grid.cols if board else 0,
        result_key,
        tuple(sorted(selected.items())),
    )


def _layer_key(scene: Scene, selected: dict[int, int]) -> tuple:
    return _make_layer_key(
        scene.epoch, scene.board, scene.results or (), selected
    )


def _rotate_hidden_cells(hidden: np.ndarray, k: int) -> np.ndarray:
    """Rotate a cell-grid mask using the same k convention as rotate_reads."""
    k %= 4
    if k == 0:
        return hidden.copy()
    rows, cols = hidden.shape[:2]
    if k == 2:
        return hidden[::-1, ::-1].copy()
    out = np.zeros((cols, rows), dtype=bool)
    if k == 1:
        for r in range(rows):
            for c in range(cols):
                if hidden[r, c]:
                    out[c, rows - 1 - r] = True
    else:
        for r in range(rows):
            for c in range(cols):
                if hidden[r, c]:
                    out[cols - 1 - c, r] = True
    return out


@dataclass(frozen=True)
class _FinalizedRead:
    orientation: object
    results: tuple[Result, ...]
    layer: object
    orient_ms: float = 0.0
    search_ms: float = 0.0


@dataclass
class _PendingFinalize:
    epoch: int
    done: threading.Event = field(default_factory=threading.Event)
    thread: Optional[threading.Thread] = None
    result: Optional[_FinalizedRead] = None
    error: Optional[BaseException] = None
    started_ns: int = field(default_factory=time.perf_counter_ns)


class Session:
    def __init__(
        self,
        queries: Sequence[Query],
        bank: Bank,
        config: AppConfig,
        atlas=None,
    ) -> None:
        self.queries = tuple(queries)
        self.bank = bank
        self.atlas = atlas
        self.config = config
        self.scene = Scene()
        self.grid: Optional[Grid] = None
        self.tracks: Optional[flow.Tracks] = None
        self.prev_gray: Optional[np.ndarray] = None
        self.last_quad: Optional[np.ndarray] = None
        self.display_quad: Optional[np.ndarray] = None
        self.raw_pose: Optional[Pose] = None
        self.last_time: Optional[float] = None
        self.stable_count = 0
        self.stale_reference_frames = 0
        self.observations: list[tuple] = []
        self.observation_hidden: list[np.ndarray] = []
        self.last_rectified: Optional[np.ndarray] = None
        self.reference_focus: Optional[float] = None
        self.reference_committed = False
        self._clean_reference_k0: Optional[np.ndarray] = None
        self.visibility_state = visibility.VisibilityState()
        self.last_raw_visibility: Optional[Visibility] = None
        self.identity_suspects = 0
        self.frame_count = 0
        self.last_detection_frame = -999
        self.full_detections = 0
        self.presented_frames = 0
        self.low_track_events = 0
        self.last_stage_ms: dict[str, float] = {}
        self.last_frame_full_detection = False
        self._pending_finalize: Optional[_PendingFinalize] = None
        self._orientation_resolved = False
        self._orientation_pending = False
        self._orientation_ambiguous = False
        self._visibility_ref_owner: Optional[np.ndarray] = None
        self._visibility_ref_grid_key: Optional[tuple] = None
        self._visibility_ref_model: Optional[visibility.ReferenceModel] = None
        self.search_cache: dict[tuple, tuple[Result, ...]] = {}
        self.search_runs = 0
        self.search_cache_hits = 0
        self.use_pitch = "pitch" in config.extras
        self.use_focus = "focus" in config.extras
        self.use_fb = "fb" in config.extras
        self.euro_filter = CornerFilter() if "euro" in config.extras else None
        self.chamfer_templates = (
            chamfer_bank_templates(bank)
            if "chamfer" in config.extras and config.language == "en"
            else None
        )

    # ------------------------------------------------------------------ public
    def reset(self) -> None:
        epoch = self.scene.epoch + 1
        self.scene = Scene(epoch=epoch, state=State.SEARCH)
        self.grid = None
        self.tracks = None
        self.prev_gray = None
        self.last_quad = None
        self.display_quad = None
        self.raw_pose = None
        self.last_time = None
        self.stable_count = 0
        self.stale_reference_frames = 0
        self.observations = []
        self.observation_hidden = []
        self.last_rectified = None
        self.reference_focus = None
        self.reference_committed = False
        self._clean_reference_k0 = None
        self.visibility_state.reset()
        self.last_raw_visibility = None
        self.identity_suspects = 0
        self.low_track_events = 0
        self.last_stage_ms.clear()
        self.last_frame_full_detection = False
        self._pending_finalize = None
        self._orientation_resolved = False
        self._orientation_pending = False
        self._orientation_ambiguous = False
        self._visibility_ref_owner = None
        self._visibility_ref_grid_key = None
        self._visibility_ref_model = None
        self.search_cache.clear()
        self.search_runs = 0
        self.search_cache_hits = 0
        if self.euro_filter is not None:
            self.euro_filter.reset()

    def cycle_paths(self) -> bool:
        """Advance every multi-path word to its next alternative."""
        if not self.scene.results or self.scene.board is None:
            return False
        changed = False
        for result in self.scene.results:
            if not result.found or len(result.paths) <= 1:
                continue
            current = int(self.scene.selected.get(result.query.id, 0))
            self.scene.selected[result.query.id] = (current + 1) % len(result.paths)
            changed = True
        if changed:
            self.scene.layer = make_layer(
                self.scene.board,
                self.scene.results,
                self.scene.selected,
                self.config.render,
                key=_layer_key(self.scene, self.scene.selected),
                free_mode=self.config.mode == "free",
            )
        return changed

    def process_still(self, frame, prep) -> Scene:
        """Process one image as a fresh scene, bypassing temporal waits."""
        self.reset()
        self.frame_count = 1
        self.last_stage_ms.clear()
        self.last_frame_full_detection = False
        t0 = time.perf_counter_ns()
        result = detect_grid(
            prep,
            self.config.grid,
            self.config.preprocess,
            use_pitch=self.use_pitch,
        )
        self._mark("detect", t0)
        self.last_frame_full_detection = True
        self.full_detections += 1
        self.scene.message = ""
        if isinstance(result, NoGrid):
            self.scene.state = State.SEARCH
            self.scene.message = result.reason
            return self.scene
        assert isinstance(result, Grid)
        self.grid = result
        rectified = warp_board(
            prep.gray, result.H, result.rows, result.cols, result.pitch
        )
        t0 = time.perf_counter_ns()
        candidates = evaluate_orientations(
            rectified,
            result,
            self.bank,
            self.queries,
            self.config.reader,
            language=self.config.language,
            atlas=self.atlas,
            chamfer_templates=self.chamfer_templates,
            search_config=self.config.search,
            mode=self.config.mode,
        )
        orientation = choose_orientation(candidates)
        self._mark("orient", t0)
        plausibility = board_plausibility(
            rotate_image(rectified, orientation.k),
            orientation.board.grid,
            orientation.board.reads,
            self.config.reader,
            language=self.config.language,
        )
        if not plausibility.ok:
            self.scene.state = State.SEARCH
            self.scene.message = plausibility.reason
            self.grid = None
            return self.scene
        board = orientation.board
        t0 = time.perf_counter_ns()
        results = self._solve(board)
        self._mark("search", t0)
        self.scene.board = board
        self.scene.results = results
        self.scene.orientation_ambiguous = orientation.ambiguous
        self.scene.state = State.TRACK
        self.scene.pose = Pose(
            G=board.grid.G, quad=board.grid.corners, valid=True
        )
        self.scene.visibility = visibility.all_visible(
            (board.grid.height, board.grid.width), board.rows, board.cols
        )
        self.scene.reference = warp_board(
            prep.gray, board.grid.H, board.rows, board.cols, board.grid.pitch
        )
        self.scene.layer = make_layer(
            board,
            results,
            self.scene.selected,
            self.config.render,
            key=_layer_key(self.scene, self.scene.selected),
            free_mode=self.config.mode == "free",
        )
        self.scene.message = (
            f"{board.rows}x{board.cols} still"
            + (" AMBIGUOUS" if orientation.ambiguous else "")
        )
        self.grid = board.grid
        self.last_rectified = rectified
        self.last_quad = board.grid.corners.copy()
        self.display_quad = board.grid.corners.copy()
        self.raw_pose = self.scene.pose
        self.reference_committed = True
        self._clean_reference_k0 = None
        self.visibility_state.reset()
        self.last_raw_visibility = None
        self.observation_hidden = []
        return self.scene

    def step(self, frame, prep) -> Scene:
        """Advance a live session by one presented frame."""
        self.frame_count += 1
        self.presented_frames += 1
        self.last_stage_ms.clear()
        self.last_frame_full_detection = False
        current_time = (
            float(frame.source_time_s)
            if frame.source_time_s is not None
            else frame.arrival_ns / 1e9
        )
        previous_time = self.last_time
        dt = (
            current_time - previous_time if previous_time is not None else 1.0 / 30.0
        )
        self.last_time = current_time
        if (
            previous_time is not None
            and dt * 1000.0 > self.config.source.max_gap_ms
            and self.scene.state in (State.LOCK, State.READ, State.TRACK)
        ):
            self._purge()
            self.scene.message = f"frame gap {dt * 1000:.0f} ms; reseeking"
            self.prev_gray = prep.gray.copy()
            return self.scene
        try:
            if self.scene.state == State.SEARCH:
                self._step_search(prep)
            elif self.scene.state == State.LOCK:
                self._step_lock(prep, dt)
            elif self.scene.state == State.READ:
                self._step_read(prep, dt)
            elif self.scene.state == State.TRACK:
                self._step_track(prep, dt)
            elif self.scene.state == State.LOST:
                self._step_lost(prep)
        finally:
            self.prev_gray = prep.gray.copy()
        if self._pending_finalize is not None:
            self._poll_pending(prep)
        return self.scene

    def _mark(self, name: str, start_ns: int) -> None:
        elapsed = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        self.last_stage_ms[name] = self.last_stage_ms.get(name, 0.0) + elapsed

    def _visibility_reference_model(self) -> Optional[visibility.ReferenceModel]:
        reference = self.scene.reference
        if reference is None or self.grid is None:
            return None
        grid_key = (self.grid.rows, self.grid.cols, int(self.grid.pitch))
        model = self._visibility_ref_model
        if (
            model is not None
            and self._visibility_ref_owner is reference
            and self._visibility_ref_grid_key == grid_key
            and model.shape == tuple(reference.shape)
        ):
            return model
        model = visibility.prepare_reference(
            reference,
            int(self.grid.pitch),
            self.grid.rows,
            self.grid.cols,
        )
        self._visibility_ref_owner = reference
        self._visibility_ref_grid_key = grid_key
        self._visibility_ref_model = model
        return model

    def _focus_value(self, rectified: np.ndarray) -> float:
        if self.use_focus and self.grid is not None:
            mask = (
                255 - self.scene.visibility.mask
                if self.scene.visibility is not None
                else None
            )
            return focus_extra.measure(rectified, mask, self.grid.pitch)
        if self.grid is None:
            return 0.0
        return quality.focus_score(
            rectified, self.grid.rows, self.grid.cols, self.grid.pitch
        )

    # --------------------------------------------------------------- internals
    def _set_state(self, event: str, message: str = "") -> None:
        self.scene.state = state.transition(self.scene.state, event)
        self.scene.message = message

    def _purge(self) -> None:
        epoch = self.scene.epoch + 1
        self.scene = Scene(epoch=epoch, state=State.LOST)
        if self.euro_filter is not None:
            self.euro_filter.reset()
        self.grid = None
        self.tracks = None
        self.prev_gray = None
        self.last_quad = None
        self.display_quad = None
        self.raw_pose = None
        self.last_time = None
        self.stable_count = 0
        self.stale_reference_frames = 0
        self.observations = []
        self.observation_hidden = []
        self.last_rectified = None
        self.reference_focus = None
        self.reference_committed = False
        self._clean_reference_k0 = None
        self.visibility_state.reset()
        self.last_raw_visibility = None
        self.identity_suspects = 0
        self._pending_finalize = None
        self._orientation_resolved = False
        self._orientation_pending = False
        self._orientation_ambiguous = False
        self._visibility_ref_owner = None
        self._visibility_ref_grid_key = None
        self._visibility_ref_model = None

    def _step_search(self, prep) -> None:
        if self.frame_count - self.last_detection_frame < self.config.tracking.full_detection_interval:
            self.scene.message = "searching for grid"
            return
        self.last_detection_frame = self.frame_count
        self.full_detections += 1
        self.last_frame_full_detection = True
        t0 = time.perf_counter_ns()
        result = detect_grid(
            prep,
            self.config.grid,
            self.config.preprocess,
            use_pitch=self.use_pitch,
        )
        self._mark("detect", t0)
        if isinstance(result, NoGrid):
            self.scene.message = result.reason
            return
        assert isinstance(result, Grid)
        self.grid = result
        self.tracks = flow.seed(
            prep.gray, result, self.config.tracking, self.scene.visibility
        )
        rectified = warp_board(
            prep.gray, result.H, result.rows, result.cols, result.pitch
        )
        self.last_rectified = rectified
        # Provisional candidate reference until a fully clean READ observation
        # is accepted; it is never used as the permanent tracking reference.
        self.scene.reference = rectified.copy()
        self.reference_committed = False
        self._clean_reference_k0 = None
        self.reference_focus = self._focus_value(rectified)
        self.scene.pose = Pose(G=result.G, quad=result.corners, valid=True)
        self.scene.visibility = visibility.all_visible(
            (rectified.shape[0], rectified.shape[1]), result.rows, result.cols
        )
        self.visibility_state.reset()
        self.last_raw_visibility = None
        self.stable_count = 0
        self.stale_reference_frames = 0
        self.observations = []
        self.observation_hidden = []
        self._orientation_resolved = False
        self._orientation_pending = False
        self._orientation_ambiguous = False
        self.last_quad = result.corners
        self.display_quad = result.corners.copy()
        self.raw_pose = self.scene.pose
        if self.euro_filter is not None:
            self.euro_filter.reset()
        self._set_state("grid_found", "hold the sheet still")

    def _track(self, prep, dt: float) -> Optional[np.ndarray]:
        if self.grid is None or self.tracks is None or self.prev_gray is None:
            return None
        t0 = time.perf_counter_ns()
        tracks, pose = flow.advance(
            self.prev_gray,
            prep.gray,
            self.tracks,
            self.grid,
            self.config.tracking,
            prior_quad=self.last_quad,
            use_fb=self.use_fb,
        )
        self._mark("track", t0)
        if not pose.valid or pose.G is None or pose.quad is None:
            self._purge()
            self.scene.message = pose.reason or "sheet lost"
            return None
        self.tracks = tracks
        self.raw_pose = pose
        self.last_quad = pose.quad
        display = stabilize(
            pose.quad,
            self.display_quad,
            dt,
            self.grid.rows,
            self.grid.cols,
            self.config.render,
        )
        if self.euro_filter is not None:
            display = self.euro_filter.update(pose.quad, self.last_time or 0.0)
            if not is_convex(display):
                display = pose.quad
        self.display_quad = display
        try:
            G_display = quad_to_G(
                display, self.grid.rows, self.grid.cols, self.grid.pitch
            )
        except ValueError:
            display = pose.quad
            self.display_quad = display
            G_display = pose.G
        self.grid = Grid(
            rows=self.grid.rows,
            cols=self.grid.cols,
            pitch=self.grid.pitch,
            corners=pose.quad,
            H=np.linalg.inv(pose.G),
            G=pose.G,
            quality=self.grid.quality,
        )
        self.scene.pose = Pose(
            G=G_display,
            quad=display,
            inliers=pose.inliers,
            ratio=pose.ratio,
            median_px=pose.median_px,
            valid=True,
        )
        rectified = warp_board(
            prep.gray, self.grid.H, self.grid.rows, self.grid.cols, self.grid.pitch
        )
        self.last_rectified = rectified
        t0 = time.perf_counter_ns()
        raw_visibility = visibility.compare(
            self.scene.reference,
            rectified,
            self.grid.rows,
            self.grid.cols,
            self.grid.pitch,
            self.config.tracking,
            reference_model=self._visibility_reference_model(),
        )
        self.last_raw_visibility = raw_visibility
        self.scene.visibility = self.visibility_state.update(
            raw_visibility,
            self.grid.rows,
            self.grid.cols,
            self.config.tracking,
        )
        self._mark("visibility", t0)
        if self.tracks.size < self.config.tracking.replenish_below:
            t0 = time.perf_counter_ns()
            self.tracks = flow.replenish(
                prep.gray,
                self.grid,
                pose,
                self.tracks,
                self.config.tracking,
                visibility=self.scene.visibility,
            )
            self._mark("replenish", t0)
            floor = max(
                self.config.tracking.min_inliers,
                self.config.tracking.replenish_below // 2,
            )
            if self.tracks.size < floor:
                self.low_track_events += 1
                self._purge()
                self.scene.message = "insufficient track points; reseeking"
                return None
        return rectified

    def _step_lock(self, prep, dt: float) -> None:
        prev_quad = self.last_quad
        rectified = self._track(prep, dt)
        if rectified is None:
            return
        t0 = time.perf_counter_ns()
        q = quality.eligible(
            prev_quad,
            self.raw_pose,
            rectified,
            self.scene.visibility,
            dt,
            self.grid.rows,
            self.grid.cols,
            self.grid.pitch,
            self.config.tracking,
            reference_focus=(
                self.reference_focus if self.reference_committed else None
            ),
            focus_value=self._focus_value(rectified) if self.use_focus else None,
        )
        self._mark("quality", t0)
        self.last_quad = self.raw_pose.quad if self.raw_pose else None
        if self._reference_is_stale(q):
            self._refresh_reference(rectified)
            self.scene.message = "view changed; hold the sheet still"
            return
        min_visible = self.config.tracking.min_visible_fraction
        stabilize_frames = max(1, int(self.config.tracking.stabilize_frames))
        if q.stable and q.sharp and q.visible_fraction >= min_visible:
            self.stable_count += 1
            self.scene.message = f"stabilizing {self.stable_count}/{stabilize_frames}"
        else:
            self.stable_count = 0
            self.scene.message = q.reason or "hold the sheet still"
        if self.stable_count >= stabilize_frames:
            self.observations = []
            self.observation_hidden = []
            if not self._orientation_resolved:
                self._orientation_pending = True
            self._set_state("locked", "reading letters")

    def _step_read(self, prep, dt: float) -> None:
        prev_quad = self.last_quad
        rectified = self._track(prep, dt)
        if rectified is None:
            return
        t0 = time.perf_counter_ns()
        q = quality.eligible(
            prev_quad,
            self.raw_pose,
            rectified,
            self.scene.visibility,
            dt,
            self.grid.rows,
            self.grid.cols,
            self.grid.pitch,
            self.config.tracking,
            reference_focus=(
                self.reference_focus if self.reference_committed else None
            ),
            focus_value=self._focus_value(rectified) if self.use_focus else None,
        )
        self._mark("quality", t0)
        self.last_quad = self.raw_pose.quad if self.raw_pose else None
        if not q.stable:
            self.observations = []
            self.observation_hidden = []
            self.stable_count = 0
            self._set_state("unstable", q.reason or "sheet moving")
            return
        if self._reference_is_stale(q):
            self._restart_unclear_reading(
                rectified, "view changed; hold the sheet still"
            )
            return
        if not q.sharp:
            self.scene.message = q.reason or "waiting for a sharp frame"
            return
        if q.visible_fraction < self.config.tracking.min_visible_fraction:
            self.scene.message = q.reason or "insufficient clear cells"
            return
        if self._orientation_pending:
            rectified, reads = self._resolve_live_orientation(rectified, prep)
        else:
            t0 = time.perf_counter_ns()
            reads = observe_board(
                rectified,
                self.grid,
                self.bank,
                self.config.reader,
                language=self.config.language,
                atlas=self.atlas,
                chamfer_templates=self.chamfer_templates,
            )
            self._mark("read", t0)
        hidden_now = np.zeros((self.grid.rows, self.grid.cols), dtype=bool)
        if (
            self.scene.visibility is not None
            and self.scene.visibility.hidden.shape == hidden_now.shape
        ):
            hidden_now = self.scene.visibility.hidden.copy()
        # Capture the fixed clean reference from the first fully clear
        # observation; tracking never overwrites it afterwards.
        if not self.reference_committed and not bool(hidden_now.any()) and (
            self.scene.visibility is None
            or not bool(np.any(self.scene.visibility.mask))
        ):
            self._clean_reference_k0 = rectified.copy()
            self.scene.reference = rectified.copy()
            self.reference_committed = True
            self.reference_focus = self._focus_value(rectified)
        self.observations.append(reads)
        self.observation_hidden.append(hidden_now)
        if len(self.observations) < self.config.tracking.min_votes:
            self.scene.message = f"reading {len(self.observations)}/{self.config.tracking.min_votes}"
            return
        t0 = time.perf_counter_ns()
        voted = vote.commit(
            self.observations,
            self.grid.rows,
            self.grid.cols,
            self.config.tracking,
            hidden_masks=self.observation_hidden,
        )
        self._mark("vote", t0)
        unknown = sum(1 for read in voted if not read.valid or read.letter == "?")
        unknown_fraction = unknown / max(1, len(voted))
        if unknown_fraction > self.config.tracking.max_unknown_fraction:
            if len(self.observations) < self.config.tracking.max_votes:
                self.scene.message = "waiting for clearer letters"
                return
            self._restart_unclear_reading(
                rectified, "sheet unclear; remove occlusion or improve light"
            )
            return
        plausibility = board_plausibility(
            rectified,
            self.grid,
            voted,
            self.config.reader,
            language=self.config.language,
            plausible_reads=(
                self.observations[-1] if self.observations else None
            ),
        )
        if not plausibility.ok:
            if len(self.observations) < self.config.tracking.max_votes:
                self.scene.message = "waiting for letter-like glyphs"
                return
            self._purge()
            self.scene.message = plausibility.reason
            return
        if not self.reference_committed or self._clean_reference_k0 is None:
            self._restart_unclear_reading(
                rectified, "sheet unclear; hold the full grid clear"
            )
            return
        board = Board(
            grid=self.grid,
            cells=build_cells(self.grid),
            reads=voted,
            letters=tuple(read.letter for read in voted),
            k=0,
        )
        if self.config.async_finalize:
            self._start_async_finalization(rectified, board)
            self.observations = []
            self.observation_hidden = []
            self.stable_count = 0
            self.scene.overlay_suppressed = False
            self.scene.sheet_replaced = False
            if self.euro_filter is not None:
                self.euro_filter.reset()
            self._set_state("committed", "solving letters")
            return
        finalized = self._compute_finalization(
            rectified=rectified,
            grid=self.grid,
            board=board,
            observations=tuple(self.observations),
            epoch=self.scene.epoch,
            selected=dict(self.scene.selected),
            resolved_orientation=self._orientation_resolved,
            orientation_ambiguous=self._orientation_ambiguous,
        )
        self.last_stage_ms["orient"] = finalized.orient_ms
        self.last_stage_ms["search"] = finalized.search_ms
        self._apply_finalized(finalized, prep)
        orientation = finalized.orientation
        self._set_state(
            "committed",
            f"TRACK {orientation.board.rows}x{orientation.board.cols}"
            + (" ambiguous orientation" if orientation.ambiguous else ""),
        )

    def _resolve_live_orientation(
        self, rectified: np.ndarray, prep
    ) -> tuple[np.ndarray, tuple]:
        """Resolve the board's upright orientation before live READ voting.

        A small camera roll can make grid corner ordering flip its cyclic
        anchor, rotating the k=0 rectified board by 90/180/270 degrees.  Live
        voting must run in the resolved orientation; otherwise a sideways k=0
        read fails the validity gates forever after the camera moves.
        """
        self._orientation_pending = False
        t0 = time.perf_counter_ns()
        reads_k0 = observe_board(
            rectified,
            self.grid,
            self.bank,
            self.config.reader,
            language=self.config.language,
            atlas=self.atlas,
            chamfer_templates=self.chamfer_templates,
        )
        self._mark("read", t0)
        board_k0 = Board(
            grid=self.grid,
            cells=build_cells(self.grid),
            reads=reads_k0,
            letters=tuple(read.letter for read in reads_k0),
            k=0,
        )
        t0 = time.perf_counter_ns()
        orientation = choose_orientation(
            evaluate_orientations(
                rectified,
                self.grid,
                self.bank,
                self.queries,
                self.config.reader,
                board_k0=board_k0,
                language=self.config.language,
                atlas=self.atlas,
                chamfer_templates=self.chamfer_templates,
                search_config=self.config.search,
                mode=self.config.mode,
            )
        )
        self._mark("orient", t0)
        k = int(orientation.k) % 4
        self._orientation_resolved = True
        self._orientation_ambiguous = bool(orientation.ambiguous)
        if k == 0:
            return rectified, orientation.board.reads
        old_grid = self.grid
        old_shape = rectified.shape[:2]
        old_visibility = self.scene.visibility
        current_grid = rotate_grid(old_grid, k)
        oriented_rect = rotate_image(rectified, k)
        hidden_new = np.zeros(
            (current_grid.rows, current_grid.cols), dtype=bool
        )
        if (
            old_visibility is not None
            and old_visibility.hidden.shape == (old_grid.rows, old_grid.cols)
        ):
            hidden_new = _rotate_hidden_cells(old_visibility.hidden, k)
        oriented_mask = np.zeros(
            (oriented_rect.shape[0], oriented_rect.shape[1]), dtype=np.uint8
        )
        if (
            old_visibility is not None
            and old_visibility.mask.size
            and old_visibility.mask.shape[:2] == old_shape
        ):
            oriented_mask = rotate_image(old_visibility.mask, k)
        fraction = 1.0 - float(np.mean(hidden_new)) if hidden_new.size else 1.0
        self.grid = current_grid
        self.scene.pose = Pose(
            G=current_grid.G,
            quad=current_grid.corners,
            valid=True,
        )
        self.raw_pose = self.scene.pose
        self.display_quad = current_grid.corners.copy()
        self.last_quad = current_grid.corners.copy()
        self.scene.reference = oriented_rect.copy()
        self.scene.visibility = Visibility(
            mask=oriented_mask,
            hidden=hidden_new,
            fraction=fraction,
        )
        self.visibility_state.reset()
        self.last_raw_visibility = None
        self.reference_focus = self._focus_value(oriented_rect)
        self.tracks = flow.seed(
            prep.gray, current_grid, self.config.tracking
        )
        self.last_rectified = oriented_rect
        return oriented_rect, orientation.board.reads

    def _compute_finalization(
        self,
        *,
        rectified: np.ndarray,
        grid: Grid,
        board: Board,
        observations: Sequence[Sequence],
        epoch: int,
        selected: dict[int, int],
        resolved_orientation: bool = False,
        orientation_ambiguous: bool = False,
    ) -> _FinalizedRead:
        t0 = time.perf_counter_ns()
        if resolved_orientation:
            # Live READ already resolved orientation and rotated the tracked
            # grid/observations upright before voting.  Re-running the
            # four-way orientation search here would duplicate a ~0.4 s
            # worker pass and use the same word-count outcome.
            k0_rows, k0_cols = grid.rows, grid.cols
            evidence = [
                rotate_reads(observation, k0_rows, k0_cols, 0)
                for observation in observations[-3:]
            ]
            results = self._solve(board, evidence=evidence)
            orientation = Orientation(
                k=0,
                board=board,
                results=results,
                ambiguous=bool(orientation_ambiguous),
            )
            t1 = t2 = time.perf_counter_ns()
        else:
            orientation = choose_orientation(
                evaluate_orientations(
                    rectified,
                    grid,
                    self.bank,
                    self.queries,
                    self.config.reader,
                    board_k0=board,
                    language=self.config.language,
                    atlas=self.atlas,
                    chamfer_templates=self.chamfer_templates,
                    search_config=self.config.search,
                    mode=self.config.mode,
                )
            )
            t1 = time.perf_counter_ns()
            k0_rows, k0_cols = grid.rows, grid.cols
            evidence = [
                rotate_reads(observation, k0_rows, k0_cols, orientation.k)
                for observation in observations[-3:]
            ]
            results = self._solve(orientation.board, evidence=evidence)
            t2 = time.perf_counter_ns()
        key = _make_layer_key(
            epoch, orientation.board, results, selected
        )
        layer = make_layer(
            orientation.board,
            results,
            selected,
            self.config.render,
            key=key,
            free_mode=self.config.mode == "free",
        )
        return _FinalizedRead(
            orientation=orientation,
            results=results,
            layer=layer,
            orient_ms=(t1 - t0) / 1_000_000.0,
            search_ms=(t2 - t1) / 1_000_000.0,
        )

    def _start_async_finalization(
        self, rectified: np.ndarray, board: Board
    ) -> None:
        # Snapshot every mutable input; the main loop keeps tracking fresh
        # frames while the worker resolves orientation, solves and builds the
        # overlay layer.
        rectified_snapshot = rectified.copy()
        grid_snapshot = self.grid
        observations = tuple(self.observations)
        epoch = self.scene.epoch
        selected = dict(self.scene.selected)
        resolved_orientation = bool(self._orientation_resolved)
        orientation_ambiguous = bool(self._orientation_ambiguous)
        pending = _PendingFinalize(epoch=epoch)
        self._pending_finalize = pending

        def worker() -> None:
            try:
                pending.result = self._compute_finalization(
                    rectified=rectified_snapshot,
                    grid=grid_snapshot,
                    board=board,
                    observations=observations,
                    epoch=epoch,
                    selected=selected,
                    resolved_orientation=resolved_orientation,
                    orientation_ambiguous=orientation_ambiguous,
                )
            except BaseException as exc:  # surfaced on the main thread
                pending.error = exc
            finally:
                pending.done.set()

        thread = threading.Thread(
            target=worker, name="ar-wordsearch-finalize", daemon=True
        )
        pending.thread = thread
        thread.start()

    def _apply_finalized(self, finalized: _FinalizedRead, prep) -> None:
        orientation = finalized.orientation
        k = int(orientation.k) % 4
        # During async finalization the tracker keeps advancing the k=0 grid;
        # rotate that current tracked grid into the resolved orientation rather
        # than using the stale grid captured when the worker started.
        current_grid = (
            rotate_grid(self.grid, k)
            if self.grid is not None
            else orientation.board.grid
        )
        final_board = replace(
            orientation.board,
            grid=current_grid,
            cells=build_cells(current_grid),
        )
        results = finalized.results
        self.grid = current_grid
        self.scene.board = final_board
        self.scene.results = results
        self.scene.orientation_ambiguous = bool(orientation.ambiguous)
        self.scene.pose = Pose(
            G=current_grid.G,
            quad=current_grid.corners,
            valid=True,
        )
        self.raw_pose = self.scene.pose
        self.display_quad = current_grid.corners.copy()
        self.last_quad = current_grid.corners.copy()
        self.scene.visibility = visibility.all_visible(
            (current_grid.height, current_grid.width),
            final_board.rows,
            final_board.cols,
        )
        # Align the saved clean reference with the resolved board orientation
        # rather than reading the current (possibly occluded) frame again.
        if self._clean_reference_k0 is not None:
            self.scene.reference = rotate_image(
                self._clean_reference_k0, orientation.k
            ).copy()
        self._clean_reference_k0 = None
        self.reference_committed = True
        self.visibility_state.reset()
        self.last_raw_visibility = None
        self.reference_focus = self._focus_value(self.scene.reference)
        self.tracks = flow.seed(prep.gray, current_grid, self.config.tracking)
        self.scene.layer = finalized.layer
        self.observations = []
        self.observation_hidden = []
        self.stable_count = 0
        self.scene.overlay_suppressed = False
        self.scene.sheet_replaced = False
        if self.euro_filter is not None:
            self.euro_filter.reset()
        self.scene.message = (
            f"TRACK {final_board.rows}x{final_board.cols}"
            + (" ambiguous orientation" if orientation.ambiguous else "")
        )

    def _poll_pending(self, prep) -> None:
        pending = self._pending_finalize
        if pending is None:
            return
        if pending.epoch != self.scene.epoch:
            self._pending_finalize = None
            return
        if not pending.done.is_set():
            return
        self._pending_finalize = None
        if pending.error is not None:
            raise pending.error
        if self.scene.state != State.TRACK or pending.result is None:
            return
        self._apply_finalized(pending.result, prep)

    def _reference_is_stale(self, q: Quality) -> bool:
        """Whether steady frames are blocked only by an outdated reference.

        The lock reference is captured in SEARCH (or on the first clear READ
        frame).  If a shadow, exposure change or hand present at that moment
        later goes away, every following frame disagrees with it: cells look
        hidden, or focus stays below its relative gate, and LOCK/READ would
        wait forever.  Only frames that are stable and sharp in absolute terms
        count, so genuine motion or defocus never triggers a recapture, and a
        single acceptable frame clears the count, so a passing hand does not.
        """
        config = self.config.tracking
        if q.stable and q.sharp and q.visible_fraction >= config.min_visible_fraction:
            self.stale_reference_frames = 0
            return False
        focused = q.focus > 0.0 if self.use_focus else q.focus >= config.min_focus
        if not q.stable or not focused:
            return False
        self.stale_reference_frames += 1
        return self.stale_reference_frames >= max(
            1, int(config.reference_refresh_frames)
        )

    def _refresh_reference(self, rectified: np.ndarray) -> None:
        """Recapture the provisional reference and drop evidence tied to it."""
        self.observations = []
        self.observation_hidden = []
        self.stable_count = 0
        self.stale_reference_frames = 0
        self.scene.reference = rectified.copy()
        self.reference_committed = False
        self._clean_reference_k0 = None
        self.visibility_state.reset()
        self.last_raw_visibility = None
        self.scene.visibility = visibility.all_visible(
            (rectified.shape[0], rectified.shape[1]),
            self.grid.rows,
            self.grid.cols,
        )
        self.reference_focus = self._focus_value(rectified)

    def _restart_unclear_reading(self, rectified: np.ndarray, message: str) -> None:
        """Restart stabilization when a persistent sheet is not clear enough."""
        self._refresh_reference(rectified)
        self._set_state("unstable", message)

    def _step_track(self, prep, dt: float) -> None:
        rectified = self._track(prep, dt)
        if rectified is None:
            return
        pending = (
            self._pending_finalize is not None
            and self._pending_finalize.epoch == self.scene.epoch
        )
        if pending:
            # Keep pose/tracks live on fresh frames while the worker finishes
            # orientation resolution and search; do not run identity/overlay
            # rebuilds against a not-yet-attached result.
            self.scene.message = "solving letters"
            return
        self.scene.message = "tracking"
        if self.scene.reference is not None and self.frame_count % self.config.tracking.identity_check_every == 0:
            check = identity.check(
                self.scene.reference,
                rectified,
                self.scene.visibility,
                self.grid.rows,
                self.grid.cols,
                self.grid.pitch,
                self.config.tracking,
            )
            if check.suspected:
                self.identity_suspects += 1
                self.scene.overlay_suppressed = True
                self.scene.message = "checking sheet identity"
                if self.identity_suspects >= self.config.tracking.identity_confirmations:
                    self._purge()
                    self.scene.message = "sheet replaced"
                    self.scene.sheet_replaced = True
                    return
            else:
                self.identity_suspects = 0
                self.scene.overlay_suppressed = False
        # Rebuild only when the result set or selected alternatives changed.
        key = _layer_key(self.scene, self.scene.selected)
        if self.scene.layer is None or self.scene.layer.key != key:
            if self.scene.board is not None and self.scene.results is not None:
                self.scene.layer = make_layer(
                    self.scene.board,
                    self.scene.results,
                    self.scene.selected,
                    self.config.render,
                    key=key,
                    free_mode=self.config.mode == "free",
                )

    def _step_lost(self, prep) -> None:
        self._set_state("tick", "searching for grid")
        self.grid = None
        self.tracks = None
        self.observations = []
        self.observation_hidden = []
        self.stable_count = 0

    def _solve(
        self,
        board: Board,
        evidence: Optional[Sequence[Sequence]] = None,
    ) -> tuple[Result, ...]:
        key = (
            board.rows,
            board.cols,
            tuple(board.letters),
            tuple(q.text for q in self.queries),
            self.config.mode,
        )
        # T4 cache: identical recognized letters reuse the cached result even
        # when live observations/evidence are available; actual letter changes
        # produce a new key and rerun the search.
        cached = self.search_cache.get(key)
        if cached is not None:
            self.search_cache_hits += 1
            return cached
        self.search_runs += 1
        if self.config.mode == "free":
            final = solve_free(
                board.letters,
                board.rows,
                board.cols,
                self.queries,
                self.config.search,
            )
            self.search_cache[key] = final
            return final
        exact = solve_exact(
            board.letters,
            board.rows,
            board.cols,
            self.queries,
            self.config.search,
        )
        # Conservative recovery only when the board contains a low-confidence
        # read; otherwise an exact absence stays absent.
        low_confidence = any(
            read.valid and read.confidence < self.config.reader.low_confidence
            for read in board.reads
        )
        results: list[Result] = []
        for result in exact:
            if (
                low_confidence
                and result.status == Status.ABSENT
                and len(result.query.text) >= self.config.search.tolerant_one_edit_min_length
            ):
                results.append(
                    retry(
                        board,
                        result.query,
                        result,
                        self.config.search,
                        evidence=evidence,
                    )
                )
            else:
                results.append(result)
        final = tuple(results)
        self.search_cache[key] = final
        return final
