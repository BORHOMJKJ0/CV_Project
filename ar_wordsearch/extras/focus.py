"""Optional T1/T4 extra: Tenengrad sharpness focus measure."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def measure(
    gray: np.ndarray,
    visible: Optional[np.ndarray] = None,
    pitch: int = 48,
) -> float:
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.8)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    energy = gx * gx + gy * gy
    energy[energy < 25.0] = 0.0
    energy = np.minimum(energy, 10000.0)
    rows = gray.shape[0] // pitch
    cols = gray.shape[1] // pitch
    values: list[float] = []
    for r in range(rows):
        for c in range(cols):
            y0 = int(r * pitch + 0.12 * pitch)
            y1 = int((r + 1) * pitch - 0.12 * pitch)
            x0 = int(c * pitch + 0.12 * pitch)
            x1 = int((c + 1) * pitch - 0.12 * pitch)
            if visible is not None:
                region = visible[y0:y1, x0:x1]
                if region.size and float(np.mean(region > 0)) < 0.5:
                    continue
            patch = energy[y0:y1, x0:x1]
            if patch.size:
                values.append(float(np.mean(patch)))
    return float(np.median(values)) if values else 0.0


def allow(value: float, threshold: float) -> bool:
    return float(value) >= float(threshold)
