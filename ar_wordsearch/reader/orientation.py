"""Four-way board orientation resolution by exact word count."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import cv2
import numpy as np

from ..config import ReaderConfig, SearchConfig
from ..types import Board, Grid, Orientation, Query, Read, Result, Status
from ..reader.board import build_board
from ..reader.templates import Bank
from ..search.free import FreeSearchIncomplete, free_word_presence
from ..search.straight import solve_exact
from ..search.tolerant import retry


def rotation_matrix(k: int, width: int, height: int) -> np.ndarray:
    """Clockwise quarter-turn matrix for a width×height image."""
    k %= 4
    if k == 0:
        return np.eye(3, dtype=np.float64)
    if k == 1:
        return np.array([[0, -1, height - 1], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
    if k == 2:
        return np.array(
            [[-1, 0, width - 1], [0, -1, height - 1], [0, 0, 1]], dtype=np.float64
        )
    return np.array([[0, 1, 0], [-1, 0, width - 1], [0, 0, 1]], dtype=np.float64)


def rotate_image(image: np.ndarray, k: int) -> np.ndarray:
    k %= 4
    if k == 0:
        return image
    if k == 1:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(image, cv2.ROTATE_180)
    return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)


def rotate_grid(grid: Grid, k: int) -> Grid:
    k %= 4
    if k == 0:
        return grid
    w, h = grid.width, grid.height
    R = rotation_matrix(k, w, h)
    H = R @ grid.H
    G = grid.G @ np.linalg.inv(R)
    rows, cols = grid.rows, grid.cols
    if k % 2 == 1:
        rows, cols = cols, rows
    # Keep corner identities aligned with the rotated canonical board corners:
    # a clockwise quarter-turn maps rotated TL,TR,BR,BL to the original
    # BL,TL,TR,BR (one cyclic shift).  Losing this shift makes tracking re-fit
    # the overlay to the wrong corner order after orientation resolution.
    corners = np.roll(
        np.asarray(grid.corners, dtype=np.float64).reshape(4, 2),
        k % 4,
        axis=0,
    )
    return Grid(
        rows=rows,
        cols=cols,
        pitch=grid.pitch,
        corners=corners,
        H=H,
        G=G,
        quality=grid.quality,
    )


def rotate_reads(
    reads: Sequence[Read], rows: int, cols: int, k: int
) -> tuple[Read, ...]:
    """Reorder k=0 cell reads into the orientation produced by ``rotate_grid``.

    Matches the clockwise quarter-turn convention used by ``rotate_image`` /
    ``rotate_grid`` (including swapped rows/columns for odd turns).  Used to
    remap live voting evidence before tolerant recovery on a resolved board.
    """
    k %= 4
    if k == 0:
        return tuple(reads)
    total = rows * cols
    out: list[Optional[Read]] = [None] * total
    for r in range(rows):
        for c in range(cols):
            index = r * cols + c
            if index >= len(reads):
                continue
            if k == 1:
                nr, nc = c, rows - 1 - r
                out_cols = rows
            elif k == 2:
                nr, nc = rows - 1 - r, cols - 1 - c
                out_cols = cols
            else:
                nr, nc = cols - 1 - c, r
                out_cols = rows
            out[nr * out_cols + nc] = reads[index]
    missing = Read(
        letter="?",
        confidence=0.0,
        top=(),
        valid=False,
        reason="missing rotated evidence",
    )
    return tuple(item if item is not None else missing for item in out)


def _mean_gap(board: Board) -> float:
    gaps: list[float] = []
    for read in board.reads:
        if read.valid and len(read.top) >= 2:
            gaps.append(float(read.top[0].score - read.top[1].score))
    return float(np.mean(gaps)) if gaps else 0.0


def _unknown_count(board: Board) -> int:
    return sum(1 for read in board.reads if not read.valid or read.letter == "?")


def _mean_confidence(board: Board) -> float:
    values = [float(read.confidence) for read in board.reads if read.valid]
    return float(np.mean(values)) if values else 0.0


def _support_words(
    board: Board,
    results: Sequence[Result],
    search: SearchConfig,
) -> int:
    """Count exact plus conservative tolerant word support for orientation only.

    The final declared results still come from ``solve_exact`` / live-tolerant
    validation; this expanded support is used solely to choose between rotated
    copies of the rectified board when exact counts tie.
    """
    supported = {r.query.text for r in results if r.status == Status.EXACT}
    for result in results:
        if result.status != Status.ABSENT or result.query.text in supported:
            continue
        recovered = retry(board, result.query, result, search, evidence=None)
        if recovered.found:
            supported.add(result.query.text)
    return len(supported)


@dataclass(frozen=True)
class OrientationCandidate:
    k: int
    board: Board
    results: tuple[Result, ...]
    exact_words: int
    unknown: int
    mean_gap: float
    support_words: int = 0
    mean_confidence: float = 0.0
    incomplete: bool = False


def evaluate_orientations(
    rectified: np.ndarray,
    grid: Grid,
    bank: Bank,
    queries: Sequence[Query],
    config: ReaderConfig | None = None,
    *,
    board_k0: Optional[Board] = None,
    language: str = "en",
    atlas=None,
    chamfer_templates=None,
    search_config: Optional[SearchConfig] = None,
    mode: str = "straight",
) -> tuple[OrientationCandidate, ...]:
    search = search_config or SearchConfig()
    free_mode = str(mode).lower() == "free"
    free_deadline: Optional[float] = None
    if free_mode and float(search.free_time_budget_ms) > 0.0:
        free_deadline = time.perf_counter() + float(
            search.free_time_budget_ms
        ) / 1000.0
    candidates: list[OrientationCandidate] = []
    for k in range(4):
        if k == 0 and board_k0 is not None:
            board = board_k0
        else:
            image = rotate_image(rectified, k)
            rotated_grid = rotate_grid(grid, k)
            board = build_board(
                image,
                rotated_grid,
                bank,
                config,
                k=k,
                language=language,
                atlas=atlas,
                chamfer_templates=chamfer_templates,
            )
        incomplete = False
        if free_mode:
            found_texts: set[str] = set()
            failure_reason = ""
            try:
                if free_deadline is None:
                    found_texts = free_word_presence(
                        board.letters,
                        board.rows,
                        board.cols,
                        queries,
                        search,
                        time_budget_ms=0.0,
                    )
                else:
                    remaining = free_deadline - time.perf_counter()
                    if remaining <= 0.0:
                        raise FreeSearchIncomplete(
                            "free-path orientation exceeded time budget"
                        )
                    found_texts = free_word_presence(
                        board.letters,
                        board.rows,
                        board.cols,
                        queries,
                        search,
                        time_budget_ms=remaining * 1000.0,
                    )
            except FreeSearchIncomplete as exc:
                incomplete = True
                failure_reason = str(exc)
            if incomplete:
                results = tuple(
                    Result(
                        query=query,
                        status=Status.INCOMPLETE,
                        found=False,
                        paths=(),
                        reason=failure_reason,
                    )
                    for query in queries
                )
                exact = 0
            else:
                results = tuple(
                    Result(
                        query=query,
                        status=(
                            Status.EXACT
                            if query.text in found_texts
                            else Status.ABSENT
                        ),
                        found=query.text in found_texts,
                        paths=(),
                    )
                    for query in queries
                )
                exact = len(
                    {q.text for q in queries if q.text in found_texts}
                )
        else:
            results = solve_exact(
                board.letters, board.rows, board.cols, queries, search
            )
            exact = len({r.query.text for r in results if r.status == Status.EXACT})
        candidates.append(
            OrientationCandidate(
                k=k,
                board=board,
                results=results,
                exact_words=exact,
                unknown=_unknown_count(board),
                mean_gap=_mean_gap(board),
                support_words=exact,
                mean_confidence=_mean_confidence(board),
                incomplete=incomplete,
            )
        )
    if len(candidates) > 1 and not free_mode:
        best_exact = max(c.exact_words for c in candidates)
        leaders = [i for i, c in enumerate(candidates) if c.exact_words == best_exact]
        if len(leaders) > 1:
            for index in leaders:
                candidate = candidates[index]
                candidates[index] = replace(
                    candidate,
                    support_words=_support_words(
                        candidate.board, candidate.results, search
                    ),
                )
    return tuple(candidates)


def choose_orientation(
    candidates: Sequence[OrientationCandidate],
) -> Orientation:
    if not candidates:
        raise ValueError("no orientation candidates")
    ranked = sorted(
        candidates,
        key=lambda c: (
            c.incomplete,
            -c.exact_words,
            -c.support_words,
            c.unknown,
            -c.mean_confidence,
            -c.mean_gap,
            c.k,
        ),
    )
    best = ranked[0]
    # A tie in word support and unknown count is left visible to the caller for
    # a live re-observation; it is not hidden behind confidence.  Any bounded
    # orientation search that ran out of budget makes the result ambiguous
    # rather than pretending the unfinished orientation had no words.
    ambiguous = any(c.incomplete for c in ranked) or (
        len(ranked) > 1
        and ranked[1].exact_words == best.exact_words
        and ranked[1].support_words == best.support_words
        and ranked[1].unknown == best.unknown
    )
    return Orientation(
        k=best.k,
        board=best.board,
        results=best.results,
        ambiguous=ambiguous,
    )
