"""Motion-gated holdover for the last successful AR result.

The live tracker can drop a sheet for a frame or two because of blur, a
reflection or a slow read.  A hand-held camera that is not moving should not
make the result flash on and off, so the application keeps the last successful
scene while the view is nearly unchanged and drops it on a sharp move.

Holding is deliberately conservative: besides the short blurred motion
thumbnail it checks high-pass printed-content changes (so a same-pose sheet
swap cannot keep an old answer), clears immediately on identity suspicion or
confirmed replacement, and expires after a bounded number of held frames.
"""

from __future__ import annotations

import copy
from typing import Generic, Optional, TypeVar

import cv2
import numpy as np

MOTION_WIDTH = 160
MOTION_HEIGHT = 90
CONTENT_DIFF_DEFAULT = 25.0
CONTENT_MIN_PIXELS_DEFAULT = 12
MAX_HOLD_FRAMES_DEFAULT = 30
T = TypeVar("T")


def _gray(view: np.ndarray) -> np.ndarray:
    if view.ndim == 2:
        return view
    if view.ndim == 3 and view.shape[2] == 4:
        return cv2.cvtColor(view, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)


def motion_thumb(
    view: np.ndarray,
    width: int = MOTION_WIDTH,
    height: int = MOTION_HEIGHT,
) -> np.ndarray:
    """Return a small blurred grayscale image for frame-to-frame comparison."""
    small = cv2.resize(_gray(view), (width, height), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (5, 5), 0)


def mean_abs_diff(reference: np.ndarray, current: np.ndarray) -> float:
    """Mean absolute grayscale difference, or infinity for mismatched shapes."""
    if reference.shape != current.shape:
        return float("inf")
    return float(np.mean(cv2.absdiff(reference, current)))


def should_hold(
    reference: Optional[np.ndarray],
    current: Optional[np.ndarray],
    threshold: float,
) -> bool:
    """Whether the current view is still close enough to keep the last result."""
    if reference is None or current is None:
        return False
    if reference.shape != current.shape:
        return False
    return mean_abs_diff(reference, current) <= max(0.0, float(threshold))


def _content_map(view: np.ndarray) -> np.ndarray:
    gray = _gray(view).astype(np.float32)
    # Light pre-smoothing makes the check tolerant of modest defocus/blur
    # while the wider high-pass removes exposure and shadow drift.
    smooth = cv2.GaussianBlur(gray, (0, 0), 2.5)
    background = cv2.GaussianBlur(smooth, (0, 0), 10.0)
    return smooth - background


def content_changed(
    reference: np.ndarray,
    current: np.ndarray,
    *,
    diff_threshold: float = CONTENT_DIFF_DEFAULT,
    min_pixels: int = CONTENT_MIN_PIXELS_DEFAULT,
) -> bool:
    """Detect printed-content changes that a low-frequency thumbnail misses.

    The high-pass residual removes broad background/exposure variation; even a
    sparse new glyph produces a concentrated cluster of changed edge pixels.
    """
    ref_gray = _gray(reference)
    cur_gray = _gray(current)
    if ref_gray.shape != cur_gray.shape:
        return True
    diff = np.abs(_content_map(ref_gray) - _content_map(cur_gray))
    changed = int(np.count_nonzero(diff > float(diff_threshold)))
    return changed >= max(1, int(min_pixels))


class ResultHold(Generic[T]):
    """Keep the last successful value while the camera view is nearly still."""

    def __init__(
        self,
        motion_threshold: float,
        *,
        max_hold_frames: Optional[int] = MAX_HOLD_FRAMES_DEFAULT,
        content_diff_threshold: float = CONTENT_DIFF_DEFAULT,
        content_min_pixels: int = CONTENT_MIN_PIXELS_DEFAULT,
    ) -> None:
        self.motion_threshold = float(motion_threshold)
        self.max_hold_frames = (
            None if max_hold_frames is None else max(1, int(max_hold_frames))
        )
        self.content_diff_threshold = float(content_diff_threshold)
        self.content_min_pixels = max(1, int(content_min_pixels))
        self._value: Optional[T] = None
        self._reference: Optional[np.ndarray] = None
        self._content_reference: Optional[np.ndarray] = None
        self._epoch: object = None
        self._held_frames = 0

    @property
    def epoch(self) -> object:
        return self._epoch

    def update(self, value: T, view: np.ndarray, *, tracked: bool) -> Optional[T]:
        """Update with a tracked value, or return the previous value to hold."""
        if bool(getattr(value, "overlay_suppressed", False)) or bool(
            getattr(value, "sheet_replaced", False)
        ):
            self.clear()
            return None
        thumb = motion_thumb(view)
        if tracked:
            self._value = copy.copy(value)
            self._reference = thumb
            self._content_reference = _gray(view).copy()
            self._epoch = getattr(value, "epoch", None)
            self._held_frames = 0
            return None
        if self._value is None or self._reference is None:
            return None
        if (
            self.max_hold_frames is not None
            and self._held_frames >= self.max_hold_frames
        ):
            self.clear()
            return None
        if not should_hold(self._reference, thumb, self.motion_threshold):
            self.clear()
            return None
        if self._content_reference is None or content_changed(
            self._content_reference,
            view,
            diff_threshold=self.content_diff_threshold,
            min_pixels=self.content_min_pixels,
        ):
            self.clear()
            return None
        self._held_frames += 1
        return copy.copy(self._value)

    def clear(self) -> None:
        self._value = None
        self._reference = None
        self._content_reference = None
        self._epoch = None
        self._held_frames = 0


__all__ = [
    "CONTENT_DIFF_DEFAULT",
    "CONTENT_MIN_PIXELS_DEFAULT",
    "MAX_HOLD_FRAMES_DEFAULT",
    "MOTION_HEIGHT",
    "MOTION_WIDTH",
    "ResultHold",
    "content_changed",
    "mean_abs_diff",
    "motion_thumb",
    "should_hold",
]
