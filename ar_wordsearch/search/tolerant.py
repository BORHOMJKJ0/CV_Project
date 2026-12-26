"""Conservative 1–2 substitution recovery for exact-miss queries."""

from __future__ import annotations

from typing import Optional, Sequence

from ..grid.cells import DIRECTION_OFFSETS
from ..types import Board, Edit, Path, Query, Read, Result, Status
from ..config import SearchConfig


def _path_attempt(
    board: Board,
    query: Query,
    start: tuple[int, int],
    delta: tuple[int, int],
    config: SearchConfig,
) -> Optional[Path]:
    word = query.text
    length = len(word)
    r0, c0 = start
    dr, dc = delta
    r_end = r0 + dr * (length - 1)
    c_end = c0 + dc * (length - 1)
    if not (0 <= r_end < board.rows and 0 <= c_end < board.cols):
        return None
    cells: list[tuple[int, int]] = []
    edits: list[Edit] = []
    exact_positions = 0
    similarities: list[float] = []
    total_loss = 0.0
    rank3_count = 0
    for j, target in enumerate(word):
        rc = (r0 + dr * j, c0 + dc * j)
        read: Read = board.read_at(rc)
        cells.append(rc)
        if read.valid and read.letter == target:
            exact_positions += 1
            if read.top:
                similarities.append(float(read.top[0].score))
            else:
                similarities.append(float(read.confidence))
            continue
        if not read.valid or not read.top:
            return None
        s1 = float(read.top[0].score)
        chosen: Optional[int] = None
        for rank, candidate in enumerate(read.top[1:], start=2):
            if rank > 3:
                break
            if candidate.symbol != target:
                continue
            loss = s1 - float(candidate.score)
            if float(candidate.score) < config.tolerant_min_alt_score:
                continue
            if loss > config.tolerant_max_loss:
                continue
            chosen = rank
            break
        if chosen is None:
            return None
        candidate = read.top[chosen - 1]
        loss = s1 - float(candidate.score)
        edits.append(
            Edit(cell=rc, old=read.letter, new=target, rank=chosen, loss=float(loss))
        )
        similarities.append(float(candidate.score))
        total_loss += float(loss)
        if chosen == 3:
            rank3_count += 1
        if len(edits) > config.tolerant_max_edits:
            return None
    if not edits:
        return None
    edit_count = len(edits)
    if edit_count == 1 and length < config.tolerant_one_edit_min_length:
        return None
    if edit_count == 2 and length < config.tolerant_two_edit_min_length:
        return None
    if exact_positions < config.tolerant_min_exact_positions:
        return None
    if not similarities or sum(similarities) / len(similarities) < config.tolerant_min_mean_similarity:
        return None
    if edit_count == 2 and total_loss > config.tolerant_max_total_loss_two:
        return None
    cost = (
        total_loss
        + config.tolerant_edit_penalty * edit_count
        + config.tolerant_rank3_penalty * rank3_count
    )
    return Path(
        start=start,
        direction=delta,
        cells=tuple(cells),
        edits=tuple(edits),
        cost=float(cost),
    )


def retry(
    board: Board,
    query: Query,
    exact_result: Optional[Result] = None,
    config: SearchConfig | None = None,
    evidence: Optional[Sequence[Sequence[Read]]] = None,
) -> Result:
    """Return a DOUBTFUL result only when a conservative recovery is unique.

    ``evidence`` is the recent live read history (oldest to newest).  When it is
    supplied, every substitution must be supported by the target symbol in the
    top three of at least two of the last three valid reads.
    """
    config = config or SearchConfig()
    if exact_result is not None and exact_result.status == Status.EXACT:
        return exact_result
    word = query.text
    if not (config.min_word_length <= len(word) <= config.max_word_length):
        return Result(
            query=query,
            status=Status.ABSENT,
            found=False,
            reason="word length outside limits",
        )
    if len(word) < config.tolerant_one_edit_min_length:
        return Result(query=query, status=Status.ABSENT, found=False, reason="too short")
    attempts: list[Path] = []
    starts = [(r, c) for r in range(board.rows) for c in range(board.cols)]
    for start in starts:
        for delta in DIRECTION_OFFSETS:
            path = _path_attempt(board, query, start, delta, config)
            if path is not None:
                attempts.append(path)
    if not attempts:
        return Result(query=query, status=Status.ABSENT, found=False, reason="no eligible recovery")
    # Deduplicate exact ordered cell sequences (palindrome traversals and
    # same-path duplicates) while keeping the lowest cost.
    best_by_cells: dict[tuple[tuple[int, int], ...], Path] = {}
    for path in attempts:
        key = path.cells
        if key not in best_by_cells or path.cost < best_by_cells[key].cost:
            best_by_cells[key] = path
    ranked = sorted(best_by_cells.values(), key=lambda p: (p.cost, p.start))
    best = ranked[0]
    if len(ranked) > 1 and ranked[1].cost - best.cost < config.tolerant_path_margin:
        return Result(
            query=query,
            status=Status.ABSENT,
            found=False,
            reason="ambiguous tolerant paths",
        )
    if evidence is not None and config.require_live_evidence:
        recent = list(evidence)[-3:]
        for edit in best.edits:
            index = edit.cell[0] * board.cols + edit.cell[1]
            supported = 0
            for observation in recent:
                if index >= len(observation):
                    continue
                read = observation[index]
                if read.valid and any(c.symbol == edit.new for c in read.top[:3]):
                    supported += 1
            if supported < 2:
                return Result(
                    query=query,
                    status=Status.ABSENT,
                    found=False,
                    reason="insufficient live evidence for substitution",
                )
    return Result(
        query=query,
        status=Status.DOUBTFUL,
        found=True,
        paths=(best,),
        reason="found with doubt",
    )
