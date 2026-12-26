"""Per-cell temporal voting across stable observations."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Optional, Sequence

import numpy as np

from ..config import TrackingConfig
from ..reader.match import confidence_from_scores
from ..types import Candidate, Read


def commit(
    observations: Sequence[Sequence[Read]],
    rows: int,
    cols: int,
    config: TrackingConfig | None = None,
    *,
    hidden_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> tuple[Read, ...]:
    """Vote per cell, optionally ignoring reads from occluded cells.

    ``hidden_masks`` is parallel to ``observations``: a truthy entry at
    ``[row, col]`` means that observation must not contribute a vote there.
    """
    config = config or TrackingConfig()
    total = rows * cols
    voted: list[Read] = []
    for index in range(total):
        row, col = divmod(index, cols)
        reads: list[Read] = []
        for obs_index, obs in enumerate(observations):
            if index >= len(obs):
                continue
            if hidden_masks is not None and obs_index < len(hidden_masks):
                hidden = hidden_masks[obs_index]
                if (
                    hidden is not None
                    and hidden.size
                    and hidden.shape == (rows, cols)
                    and bool(hidden[row, col])
                ):
                    continue
            read = obs[index]
            if read.valid and read.letter != "?":
                reads.append(read)
        if len(reads) < config.min_votes:
            voted.append(
                Read(
                    letter="?",
                    confidence=0.0,
                    top=(),
                    valid=False,
                    reason="insufficient votes",
                )
            )
            continue
        counts = Counter(read.letter for read in reads)
        winner, support_count = counts.most_common(1)[0]
        support = support_count / len(reads)
        if support < config.min_vote_support:
            voted.append(
                Read(
                    letter="?",
                    confidence=0.0,
                    top=(),
                    valid=False,
                    reason="no stable majority",
                )
            )
            continue
        score_by_symbol: dict[str, list[float]] = defaultdict(list)
        for read in reads:
            for candidate in read.top:
                score_by_symbol[candidate.symbol].append(float(candidate.score))
        means = {
            symbol: float(np.mean(values))
            for symbol, values in score_by_symbol.items()
            if values
        }
        ordered = sorted(means.items(), key=lambda item: (-item[1], item[0]))
        if winner not in means:
            means[winner] = float(np.mean([r.confidence for r in reads]))
            ordered = sorted(means.items(), key=lambda item: (-item[1], item[0]))
        # Pin the voted winner first; rank the remainder by mean similarity.
        top_symbols = [winner]
        for symbol, _ in ordered:
            if symbol not in top_symbols:
                top_symbols.append(symbol)
            if len(top_symbols) == 3:
                break
        top = tuple(Candidate(symbol, means.get(symbol, 0.0)) for symbol in top_symbols)
        s1 = top[0].score
        s2 = top[1].score if len(top) > 1 else 0.0
        confidence = float(np.clip(confidence_from_scores(s1, s2) * support, 0.0, 1.0))
        voted.append(
            Read(
                letter=winner,
                confidence=confidence,
                top=top,
                valid=True,
                reason="" if support >= config.min_vote_support else "low vote support",
            )
        )
    return tuple(voted)
