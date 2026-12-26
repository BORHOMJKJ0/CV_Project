"""Timing primitives used by the live loop and the benchmark harness."""

from __future__ import annotations

import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from statistics import median
from typing import Iterator

import numpy as np


def now_ns() -> int:
    return time.perf_counter_ns()


@dataclass
class Timing:
    frame_id: int = -1
    start_ns: int = 0
    end_ns: int = 0
    stages: dict[str, float] = field(default_factory=dict)
    executed: dict[str, bool] = field(default_factory=dict)

    @property
    def total_ms(self) -> float:
        if self.end_ns <= self.start_ns:
            return 0.0
        return (self.end_ns - self.start_ns) / 1_000_000.0

    def as_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "total_ms": round(self.total_ms, 3),
            "stages_ms": {k: round(v, 3) for k, v in self.stages.items()},
            "executed": dict(self.executed),
        }


class StageTimer:
    """Record named stage durations for one presented frame."""

    def __init__(self, frame_id: int = -1) -> None:
        self.timing = Timing(frame_id=frame_id, start_ns=now_ns())

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed = (time.perf_counter_ns() - start) / 1_000_000.0
            self.timing.stages[name] = self.timing.stages.get(name, 0.0) + elapsed
            self.timing.executed[name] = True

    def skip(self, name: str) -> None:
        self.timing.stages.setdefault(name, 0.0)
        self.timing.executed[name] = False

    def finish(self) -> Timing:
        self.timing.end_ns = now_ns()
        return self.timing


class FpsMeter:
    """Median FPS over the last *window* completed display intervals."""

    def __init__(self, window: int = 30) -> None:
        self.window = max(2, window)
        self._timestamps: deque[int] = deque(maxlen=self.window + 1)

    def reset(self) -> None:
        self._timestamps.clear()

    def tick(self, timestamp_ns: int) -> None:
        if self._timestamps and timestamp_ns <= self._timestamps[-1]:
            return
        self._timestamps.append(timestamp_ns)

    @property
    def intervals_ms(self) -> tuple[float, ...]:
        stamps = list(self._timestamps)
        return tuple((b - a) / 1_000_000.0 for a, b in zip(stamps, stamps[1:]))

    @property
    def fps(self) -> float:
        intervals = [dt for dt in self.intervals_ms if dt > 0]
        if not intervals:
            return 0.0
        med = median(intervals)
        return 1000.0 / med if med > 0 else 0.0


def summarize_intervals(intervals_ms: list[float]) -> dict[str, float]:
    values = np.asarray([x for x in intervals_ms if x > 0], dtype=np.float64)
    if values.size == 0:
        return {"median": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
    }
