"""Interpretable shape descriptors used to break close template ties."""

from __future__ import annotations

from typing import Mapping

import cv2
import numpy as np

from ..config import ReaderConfig


def describe(mask: np.ndarray) -> Mapping[str, float]:
    binary = (mask > 0).astype(np.uint8) * 255
    ys, xs = np.nonzero(binary)
    if xs.size == 0:
        return {"holes": 0.0, "aspect": 1.0, "tail": 0.0, "foot": 0.0}
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = binary[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    contours, hierarchy = cv2.findContours(
        crop, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    holes = 0
    if hierarchy is not None:
        hierarchy = hierarchy[0]
        bbox_area = max(1, w * h)
        for i, contour in enumerate(contours):
            if hierarchy[i][3] == -1:
                continue
            if cv2.contourArea(contour) >= 0.01 * bbox_area:
                holes += 1
    tail_box = crop[int(0.75 * h) :, int(0.75 * w) :]
    tail = float(np.mean(tail_box > 0)) if tail_box.size else 0.0
    foot_box = crop[int(0.80 * h) :, :]
    foot = float(np.mean(foot_box > 0)) if foot_box.size else 0.0
    return {
        "holes": float(holes),
        "aspect": float(w) / max(1.0, float(h)),
        "tail": tail,
        "foot": foot,
    }


def penalty(
    observed: Mapping[str, float],
    template: Mapping[str, float],
    config: ReaderConfig | None = None,
) -> float:
    """Small score penalty when shape disagrees with a candidate template."""
    config = config or ReaderConfig()
    holes = abs(float(observed.get("holes", 0)) - float(template.get("holes", 0)))
    obs_aspect = max(1e-6, float(observed.get("aspect", 1.0)))
    tpl_aspect = max(1e-6, float(template.get("aspect", 1.0)))
    aspect = abs(float(np.log(obs_aspect / tpl_aspect)))
    tail = abs(float(observed.get("tail", 0.0)) - float(template.get("tail", 0.0)))
    foot = abs(float(observed.get("foot", 0.0)) - float(template.get("foot", 0.0)))
    return float(
        config.holes_penalty * min(1.0, holes)
        + config.aspect_penalty * min(1.0, aspect)
        + config.tail_penalty * tail
        + config.foot_penalty * foot
    )
