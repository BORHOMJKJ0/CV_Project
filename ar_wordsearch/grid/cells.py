"""Cell map and eight-neighbour topology."""

from __future__ import annotations

import numpy as np

from ..types import Cell, Grid, RC
from .geometry import cell_centers, project_points

# Search order used everywhere for reproducibility.
DIRECTION_OFFSETS: tuple[RC, ...] = (
    (0, 1),    # E
    (1, 1),    # SE
    (1, 0),    # S
    (1, -1),   # SW
    (0, -1),   # W
    (-1, -1),  # NW
    (-1, 0),   # N
    (-1, 1),   # NE
)

DIRECTION_NAMES: tuple[str, ...] = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")


def build_cells(grid: Grid) -> tuple[Cell, ...]:
    centers = cell_centers(grid.rows, grid.cols, grid.pitch)
    frame_centers = project_points(grid.G, centers)
    cells: list[Cell] = []
    for r in range(grid.rows):
        for c in range(grid.cols):
            idx = r * grid.cols + c
            neighbors: list[RC] = []
            for dr, dc in DIRECTION_OFFSETS:
                rr, cc = r + dr, c + dc
                if 0 <= rr < grid.rows and 0 <= cc < grid.cols:
                    neighbors.append((rr, cc))
            cells.append(
                Cell(
                    index=(r, c),
                    center_grid=centers[idx],
                    center_frame=frame_centers[idx],
                    neighbors=tuple(neighbors),
                )
            )
    return tuple(cells)


def update_centers(cells: tuple[Cell, ...], G: np.ndarray) -> tuple[Cell, ...]:
    centers = np.asarray([cell.center_grid for cell in cells], dtype=np.float64)
    frame_centers = project_points(G, centers)
    return tuple(
        Cell(
            index=cell.index,
            center_grid=cell.center_grid,
            center_frame=frame_centers[i],
            neighbors=cell.neighbors,
        )
        for i, cell in enumerate(cells)
    )
