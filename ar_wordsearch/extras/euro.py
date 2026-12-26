"""Optional T5 extra: One Euro corner smoothing filter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * np.pi * max(1e-6, cutoff))
    return 1.0 / (1.0 + tau / max(1e-6, dt))


@dataclass
class CornerFilter:
    min_cutoff: float = 1.2
    beta: float = 0.015
    d_cutoff: float = 1.0
    _x_prev: Optional[np.ndarray] = None
    _y_prev: Optional[np.ndarray] = None
    _dx_prev: Optional[np.ndarray] = None
    _t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._y_prev = None
        self._dx_prev = None
        self._t_prev = None

    def update(self, quad: np.ndarray, t_s: float) -> np.ndarray:
        x = np.asarray(quad, dtype=np.float64).reshape(4, 2)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x.copy()
            self._y_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = float(t_s)
            return x.copy()
        dt = float(t_s) - float(self._t_prev)
        if dt <= 0 or dt > 0.20:
            self.reset()
            return self.update(x, t_s)
        dx = (x - self._x_prev) / dt
        a_d = _alpha(self.d_cutoff, dt)
        edx = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = np.clip(self.min_cutoff + self.beta * np.abs(edx), self.min_cutoff, 15.0)
        # One alpha per scalar coordinate; keep the API simple and stable.
        alpha = np.array([_alpha(float(c), dt) for c in cutoff.reshape(-1)]).reshape(4, 2)
        y = alpha * x + (1.0 - alpha) * self._y_prev
        self._x_prev = x.copy()
        self._y_prev = y.copy()
        self._dx_prev = edx
        self._t_prev = float(t_s)
        return y
