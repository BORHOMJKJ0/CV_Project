"""Explicit five-state controller."""

from __future__ import annotations

from ..types import State


_TRANSITIONS: dict[tuple[State, str], State] = {
    (State.SEARCH, "grid_found"): State.LOCK,
    (State.LOCK, "locked"): State.READ,
    (State.LOCK, "lost"): State.LOST,
    (State.READ, "committed"): State.TRACK,
    (State.READ, "unstable"): State.LOCK,
    (State.READ, "lost"): State.LOST,
    (State.TRACK, "lost"): State.LOST,
    (State.TRACK, "new_sheet"): State.LOST,
    (State.LOST, "tick"): State.SEARCH,
    (State.SEARCH, "reset"): State.SEARCH,
    (State.LOCK, "reset"): State.SEARCH,
    (State.READ, "reset"): State.SEARCH,
    (State.TRACK, "reset"): State.SEARCH,
    (State.LOST, "reset"): State.SEARCH,
}


def transition(state: State, event: str) -> State:
    """Return the next state or raise for an invalid transition."""
    key = (state, event)
    if key not in _TRANSITIONS:
        raise ValueError(f"invalid transition: {state.value} --{event}-->")
    return _TRANSITIONS[key]
