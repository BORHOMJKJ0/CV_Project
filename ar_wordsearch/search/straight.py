"""Exact straight-line word search in all eight directions."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Optional, Sequence

from ..config import SearchConfig
from ..grid.cells import DIRECTION_NAMES, DIRECTION_OFFSETS
from ..types import Path, Query, RC, Result, Status


def _matches(
    letters: tuple[str, ...],
    rows: int,
    cols: int,
    start: RC,
    delta: RC,
    word: str,
) -> Optional[tuple[RC, ...]]:
    r0, c0 = start
    dr, dc = delta
    length = len(word)
    r_end = r0 + dr * (length - 1)
    c_end = c0 + dc * (length - 1)
    if not (0 <= r_end < rows and 0 <= c_end < cols):
        return None
    cells: list[RC] = []
    for j, ch in enumerate(word):
        r = r0 + dr * j
        c = c0 + dc * j
        if letters[r * cols + c] != ch:
            return None
        cells.append((r, c))
    return tuple(cells)


def _dedupe_palindrome(
    paths: list[tuple[RC, ...]], word: str
) -> list[tuple[RC, ...]]:
    if word != word[::-1] or len(paths) < 2:
        return paths
    kept: dict[tuple[RC, ...], tuple[RC, ...]] = {}
    for path in paths:
        reverse = path[::-1]
        key = min(path, reverse)
        kept[key] = key
    return list(kept.values())


def solve_exact(
    letters: Sequence[str],
    rows: int,
    cols: int,
    queries: Sequence[Query],
    config: SearchConfig | None = None,
) -> tuple[Result, ...]:
    """Return one exact/absent result per query, preserving input order."""
    config = config or SearchConfig()
    matrix = tuple(letters)
    distinct = sorted({q.text for q in queries})
    cache: dict[str, tuple[Path, ...]] = {}
    for word in distinct:
        length = len(word)
        if not (config.min_word_length <= length <= config.max_word_length):
            cache[word] = ()
            continue
        paths: list[Path] = []
        if length == 1:
            for r in range(rows):
                for c in range(cols):
                    if matrix[r * cols + c] == word:
                        paths.append(
                            Path(start=(r, c), direction=None, cells=((r, c),))
                        )
        else:
            for r in range(rows):
                for c in range(cols):
                    for delta, name in zip(DIRECTION_OFFSETS, DIRECTION_NAMES):
                        cells = _matches(
                            matrix, rows, cols, (r, c), delta, word
                        )
                        if cells is not None:
                            paths.append(
                                Path(start=(r, c), direction=delta, cells=cells)
                            )
            deduped = _dedupe_palindrome([p.cells for p in paths], word)
            if word == word[::-1]:
                by_cells = {p.cells: p for p in paths}
                paths = [by_cells[cells] for cells in deduped]
        paths.sort(key=lambda p: (p.start, _direction_rank(p.direction)))
        cache[word] = tuple(paths)

    results: list[Result] = []
    for query in queries:
        paths = cache.get(query.text, ())
        if paths:
            results.append(
                Result(query=query, status=Status.EXACT, found=True, paths=paths)
            )
        else:
            results.append(
                Result(
                    query=query,
                    status=Status.ABSENT,
                    found=False,
                    paths=(),
                    reason="not present",
                )
            )
    return tuple(results)


def _direction_rank(direction: Optional[RC]) -> int:
    if direction is None:
        return -1
    try:
        return DIRECTION_OFFSETS.index(direction)
    except ValueError:
        return len(DIRECTION_OFFSETS)


def result_paths_by_word(results: Sequence[Result]) -> dict[str, tuple[Path, ...]]:
    out: dict[str, tuple[Path, ...]] = defaultdict(tuple)
    for result in results:
        if result.found:
            out[result.query.text] = result.paths
    return dict(out)
