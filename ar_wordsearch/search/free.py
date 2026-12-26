"""Free-path (Wasla-style) word search using backtracking and a trie (B2)."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from typing import Callable, Optional, Sequence

__all__ = [
    "FreeSearchIncomplete",
    "free_word_presence",
    "solve_free",
]

from ..config import SearchConfig
from ..grid.cells import DIRECTION_OFFSETS
from ..types import Path, Query, Result, Status
from .trie import Trie, TrieNode, build_trie


class _SearchBudgetExceeded(Exception):
    """Internal cooperative abort for free-path enumeration."""


class FreeSearchIncomplete(RuntimeError):
    """Raised when existence-only free-path search hits a budget/cancel."""


def _neighbours(rows: int, cols: int) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    for r in range(rows):
        for c in range(cols):
            values: list[int] = []
            for dr, dc in DIRECTION_OFFSETS:
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols:
                    values.append(rr * cols + cc)
            out.append(tuple(values))
    return out


def _board_neighbours(rows: int, cols: int) -> list[tuple[int, ...]]:
    return _neighbours(rows, cols)


def _eligible_queries(
    queries: Sequence[Query], rows: int, cols: int, config: SearchConfig
) -> list[Query]:
    cells = max(0, rows * cols)
    return [
        query
        for query in queries
        if query.text
        and config.min_word_length <= len(query.text) <= config.max_word_length
        and len(query.text) <= cells
    ]


def _letters_feasible(
    word: str, counts: Counter[str], rows: int, cols: int
) -> bool:
    if len(word) > rows * cols:
        return False
    needed = Counter(word)
    return all(counts[ch] >= amount for ch, amount in needed.items())


def _largest_same_letter_components(
    matrix: tuple[str, ...], rows: int, cols: int
) -> dict[str, int]:
    """Largest 8-connected component size for each board letter."""
    largest: dict[str, int] = {}
    seen = [False] * len(matrix)
    for start, ch in enumerate(matrix):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        size = 0
        while stack:
            idx = stack.pop()
            size += 1
            r, c = divmod(idx, cols)
            for dr, dc in DIRECTION_OFFSETS:
                rr, cc = r + dr, c + dc
                if 0 <= rr < rows and 0 <= cc < cols:
                    nxt = rr * cols + cc
                    if not seen[nxt] and matrix[nxt] == ch:
                        seen[nxt] = True
                        stack.append(nxt)
        if size > largest.get(ch, 0):
            largest[ch] = size
    return largest


def _adjacency_feasible(
    word: str,
    edges: set[tuple[str, str]],
    component_sizes: dict[str, int],
) -> bool:
    """Necessary local conditions for a simple free path.

    Each consecutive letter pair must appear on at least one board edge, and
    a run of repeated letters needs a connected same-letter component at
    least as long as the run.  This rejects disconnected-letter puzzles before
    any exponential backtracking starts.
    """
    for left, right in zip(word, word[1:]):
        if (left, right) not in edges:
            return False
    start = 0
    length = len(word)
    while start < length:
        end = start + 1
        while end < length and word[end] == word[start]:
            end += 1
        run = end - start
        if run > 1 and component_sizes.get(word[start], 0) < run:
            return False
        start = end
    return True


def free_word_presence(
    letters: Sequence[str],
    rows: int,
    cols: int,
    queries: Sequence[Query],
    config: SearchConfig | None = None,
    *,
    time_budget_ms: Optional[float] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> set[str]:
    """Return the query texts having at least one free path (existence only).

    Impossible words are rejected by letter-count, adjacency-edge and
    same-letter component checks, and the DFS stops once all feasible words
    are found.  A positive effective ``time_budget_ms`` (or
    ``SearchConfig.free_time_budget_ms``) or ``cancel_check`` bounds the
    remaining work; exceeding it raises :class:`FreeSearchIncomplete` so
    callers never mistake an unfinished search for an empty found-word set.
    """
    config = config or SearchConfig()
    matrix = tuple(letters)
    counts = Counter(matrix)
    neighbours = _board_neighbours(rows, cols)
    starts: dict[str, list[int]] = defaultdict(list)
    edges: set[tuple[str, str]] = set()
    for index, ch in enumerate(matrix):
        starts[ch].append(index)
        for nxt in neighbours[index]:
            edges.add((ch, matrix[nxt]))
    component_sizes: Optional[dict[str, int]] = None
    feasible: list[Query] = []
    for query in _eligible_queries(queries, rows, cols, config):
        if not _letters_feasible(query.text, counts, rows, cols):
            continue
        # A same-letter run check is only needed when the word has repeats.
        if any(a == b for a, b in zip(query.text, query.text[1:])):
            if component_sizes is None:
                component_sizes = _largest_same_letter_components(
                    matrix, rows, cols
                )
        if not _adjacency_feasible(
            query.text, edges, component_sizes or {}
        ):
            continue
        feasible.append(query)
    if not feasible:
        return set()
    budget = (
        float(config.free_time_budget_ms)
        if time_budget_ms is None
        else float(time_budget_ms)
    )
    deadline = (
        time.perf_counter() + budget / 1000.0
        if budget is not None and budget > 0.0
        else None
    )
    nodes = 0

    def check_budget(force: bool = False) -> None:
        nonlocal nodes
        if not force and (nodes & 63) != 0:
            return
        if cancel_check is not None and cancel_check():
            raise FreeSearchIncomplete("free-path presence search cancelled")
        if deadline is not None and time.perf_counter() >= deadline:
            raise FreeSearchIncomplete(
                "free-path presence search exceeded time budget"
            )

    trie = build_trie(feasible)
    id_to_text = {query.id: query.text for query in feasible}
    targets = {query.text for query in feasible}
    found: set[str] = set()

    def visit(index: int, node: TrieNode, visited: int) -> bool:
        nonlocal nodes
        nodes += 1
        check_budget()
        if node.terminals:
            for query_id in node.terminals:
                found.add(id_to_text[query_id])
            if len(found) == len(targets):
                return True
        for nxt in neighbours[index]:
            bit = 1 << nxt
            if visited & bit:
                continue
            child = node.children.get(matrix[nxt])
            if child is not None and visit(nxt, child, visited | bit):
                return True
        return len(found) == len(targets)

    check_budget(force=True)
    for ch, child in trie.root.children.items():
        for start in starts.get(ch, ()):
            if visit(start, child, 1 << start):
                return found
    return found


def solve_free(
    letters: Sequence[str],
    rows: int,
    cols: int,
    queries: Sequence[Query],
    config: SearchConfig | None = None,
    *,
    time_budget_ms: Optional[float] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> tuple[Result, ...]:
    """Return all unique ordered free paths for every query.

    Enumeration is exhaustive by default (no path cap).  When a positive
    ``time_budget_ms`` (argument or ``SearchConfig.free_time_budget_ms``) or a
    ``cancel_check`` is supplied, the backtracking aborts cooperatively and
    returns explicit ``Status.INCOMPLETE`` results instead of partially
    presenting paths or claiming ABSENT.
    """
    config = config or SearchConfig()
    eligible = _eligible_queries(queries, rows, cols, config)
    eligible_ids = {query.id for query in eligible}
    trie = build_trie(eligible)
    matrix = tuple(letters)
    neighbours = _board_neighbours(rows, cols)
    starts: dict[str, list[int]] = defaultdict(list)
    for index, ch in enumerate(matrix):
        starts[ch].append(index)
    hits: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    budget = (
        float(config.free_time_budget_ms)
        if time_budget_ms is None
        else float(time_budget_ms)
    )
    deadline = (
        time.perf_counter() + budget / 1000.0
        if budget is not None and budget > 0.0
        else None
    )
    nodes = 0

    def visit(index: int, node: TrieNode, visited: int, path: list[int]) -> None:
        nonlocal nodes
        nodes += 1
        if (deadline is not None or cancel_check is not None) and (
            nodes & 63
        ) == 0:
            if deadline is not None and time.perf_counter() >= deadline:
                raise _SearchBudgetExceeded("free-path search exceeded time budget")
            if cancel_check is not None and cancel_check():
                raise _SearchBudgetExceeded("free-path search cancelled")
        if node.terminals:
            for query_id in node.terminals:
                hits[query_id].append(tuple(path))
        for nxt in neighbours[index]:
            bit = 1 << nxt
            if visited & bit:
                continue
            ch = matrix[nxt]
            child = node.children.get(ch)
            if child is not None:
                path.append(nxt)
                visit(nxt, child, visited | bit, path)
                path.pop()

    try:
        if cancel_check is not None and cancel_check():
            raise _SearchBudgetExceeded("free-path search cancelled")
        if deadline is not None and time.perf_counter() >= deadline:
            raise _SearchBudgetExceeded("free-path search exceeded time budget")
        for ch, child in trie.root.children.items():
            for start in starts.get(ch, ()):
                visit(start, child, 1 << start, [start])
    except _SearchBudgetExceeded as exc:
        reason = str(exc)
        return tuple(
            Result(
                query=query,
                status=Status.INCOMPLETE,
                found=False,
                paths=(),
                reason=reason,
            )
            for query in queries
        )

    results: list[Result] = []
    for query in queries:
        if query.id not in eligible_ids:
            results.append(
                Result(
                    query=query,
                    status=Status.ABSENT,
                    found=False,
                    reason="word length or board size outside limits",
                )
            )
            continue
        paths = hits.get(query.id, [])
        if not paths:
            results.append(
                Result(query=query, status=Status.ABSENT, found=False, reason="no free path")
            )
            continue
        unique = sorted(set(paths), key=lambda cells: tuple(cells))
        result_paths = []
        for cells in unique:
            rc_cells = tuple((index // cols, index % cols) for index in cells)
            result_paths.append(
                Path(
                    start=rc_cells[0],
                    direction=None,
                    cells=rc_cells,
                    edits=(),
                    cost=0.0,
                )
            )
        results.append(
            Result(
                query=query,
                status=Status.EXACT,
                found=True,
                paths=tuple(result_paths),
            )
        )
    return tuple(results)
