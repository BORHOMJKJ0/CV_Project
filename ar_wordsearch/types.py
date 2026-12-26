"""Shared immutable data records for the AR word-search solver.

The types in this module deliberately carry no behaviour beyond small helpers.
They are the contract between capture, geometry, recognition, tracking,
search and rendering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Optional, Sequence

import numpy as np

Point = np.ndarray
Quad = np.ndarray
Mat3 = np.ndarray
RC = tuple[int, int]


class State(str, Enum):
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


class Status(str, Enum):
    EXACT = "EXACT"
    DOUBTFUL = "DOUBTFUL"
    ABSENT = "ABSENT"
    INCOMPLETE = "INCOMPLETE"


@dataclass(frozen=True)
class Query:
    id: int
    text: str


@dataclass(frozen=True)
class Frame:
    id: int
    raw: np.ndarray
    view: np.ndarray
    arrival_ns: int
    source_time_s: Optional[float] = None
    is_still: bool = False


@dataclass(frozen=True)
class Prep:
    gray: np.ndarray
    small: np.ndarray
    S: Mat3


@dataclass(frozen=True)
class NoGrid:
    reason: str
    diagnostics: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Grid:
    rows: int
    cols: int
    pitch: int
    corners: Quad
    H: Mat3
    G: Mat3
    quality: float

    @property
    def board_size(self) -> tuple[int, int]:
        return self.cols * self.pitch, self.rows * self.pitch

    @property
    def width(self) -> int:
        return self.cols * self.pitch

    @property
    def height(self) -> int:
        return self.rows * self.pitch


@dataclass(frozen=True)
class Cell:
    index: RC
    center_grid: Point
    center_frame: Point
    neighbors: tuple[RC, ...]

    @property
    def row(self) -> int:
        return self.index[0]

    @property
    def col(self) -> int:
        return self.index[1]


@dataclass(frozen=True)
class Candidate:
    symbol: str
    score: float


@dataclass(frozen=True)
class Read:
    letter: str
    confidence: float
    top: tuple[Candidate, ...]
    valid: bool
    reason: str = ""
    scores: Optional[np.ndarray] = None
    features: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Board:
    grid: Grid
    cells: tuple[Cell, ...]
    reads: tuple[Read, ...]
    letters: tuple[str, ...]
    k: int = 0

    @property
    def rows(self) -> int:
        return self.grid.rows

    @property
    def cols(self) -> int:
        return self.grid.cols

    def index(self, rc: RC) -> int:
        return rc[0] * self.cols + rc[1]

    def at(self, rc: RC) -> str:
        return self.letters[self.index(rc)]

    def read_at(self, rc: RC) -> Read:
        return self.reads[self.index(rc)]

    def cell_at(self, rc: RC) -> Cell:
        return self.cells[self.index(rc)]


@dataclass(frozen=True)
class Edit:
    cell: RC
    old: str
    new: str
    rank: int
    loss: float


@dataclass(frozen=True)
class Path:
    start: RC
    direction: Optional[RC]
    cells: tuple[RC, ...]
    edits: tuple[Edit, ...] = ()
    cost: float = 0.0


@dataclass(frozen=True)
class Result:
    query: Query
    status: Status
    found: bool
    paths: tuple[Path, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class Pose:
    G: Optional[Mat3]
    quad: Optional[Quad]
    inliers: int = 0
    ratio: float = 0.0
    median_px: float = 0.0
    valid: bool = False
    reason: str = ""


@dataclass(frozen=True)
class Layer:
    premul: np.ndarray
    alpha: np.ndarray
    key: tuple


@dataclass
class Scene:
    epoch: int = 0
    state: State = State.SEARCH
    board: Optional[Board] = None
    pose: Optional[Pose] = None
    results: Optional[tuple[Result, ...]] = None
    layer: Optional[Layer] = None
    selected: dict[int, int] = field(default_factory=dict)
    message: str = ""
    orientation_ambiguous: bool = False
    reference: Optional[np.ndarray] = None
    reference_visibility: Optional[np.ndarray] = None
    visibility: Optional[Visibility] = None
    overlay_suppressed: bool = False
    sheet_replaced: bool = False


@dataclass(frozen=True)
class Quality:
    stable: bool
    sharp: bool
    visible_fraction: float
    focus: float
    reason: str = ""


@dataclass(frozen=True)
class Visibility:
    mask: np.ndarray
    hidden: np.ndarray
    fraction: float = 0.0


@dataclass(frozen=True)
class Observation:
    frame_id: int
    epoch: int
    k: int
    rectified: np.ndarray
    visibility: Visibility


@dataclass(frozen=True)
class Orientation:
    k: int
    board: Board
    results: tuple[Result, ...]
    ambiguous: bool = False
