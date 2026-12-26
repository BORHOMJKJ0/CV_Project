"""On-frame status strip: state, FPS, found/missing word chips."""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import cv2
import numpy as np

from ..config import RenderConfig, bgr_palette
from ..types import Scene, Status


def _colour_map(results: Sequence, config: RenderConfig) -> dict[str, tuple[int, int, int]]:
    palette = bgr_palette(config)
    mapping: dict[str, tuple[int, int, int]] = {}
    index = 0
    for result in results:
        text = result.query.text
        if text not in mapping:
            mapping[text] = palette[index % len(palette)]
            index += 1
    return mapping


def draw_status(
    image: np.ndarray,
    scene: Scene,
    fps: float,
    stage_ms: Optional[dict[str, float]] = None,
    config: RenderConfig | None = None,
    *,
    debug: bool = False,
    word_labels: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    config = config or RenderConfig()
    out = image.copy()
    h, w = out.shape[:2]
    bar_h = min(140, max(96, h // 6 + 12))
    bar = out[h - bar_h : h, :]
    overlay = bar.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 22, 30), -1)
    bar[:] = cv2.addWeighted(overlay, 0.82, bar, 0.18, 0)
    y = h - bar_h + 18
    suppressed = bool(getattr(scene, "overlay_suppressed", False))
    results = () if suppressed else (scene.results or ())
    found = sum(1 for r in results if r.found)
    total = len(results)
    head = f"{scene.state.value}   FPS {fps:4.1f}   FOUND {found}/{total}"
    if scene.message and (
        scene.state.value != "TRACK"
        or scene.message.startswith("holding")
        or scene.message.startswith("solving")
        or suppressed
    ):
        head += f"   {scene.message}"
    cv2.putText(
        out, head, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
        (235, 240, 245), 1, cv2.LINE_AA
    )
    if stage_ms:
        order = (
            "prepare", "detect", "track", "visibility", "quality",
            "replenish", "read", "vote", "orient", "search", "render",
        )
        parts = [f"{name} {stage_ms[name]:.0f}" for name in order if name in stage_ms]
        if not parts:
            parts = [f"{k} {v:.0f}" for k, v in sorted(stage_ms.items())[:10]]
        stage_text = "  |  ".join(parts) + " ms"
        cv2.putText(
            out, stage_text, (12, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
            (180, 200, 220), 1, cv2.LINE_AA,
        )
    if not results:
        return out
    colours = _colour_map(results, config)
    x = 12
    y2 = y + (40 if stage_ms else 25)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1
    for result in results:
        label = result.query.text
        if result.status == Status.DOUBTFUL:
            label = label + "?"
        elif result.status == Status.INCOMPLETE:
            label = label + "…"
        label_mask = None if word_labels is None else word_labels.get(result.query.text)
        if label_mask is not None:
            th, tw = label_mask.shape[:2]
        else:
            (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
        chip_w = tw + 14
        if x + chip_w > w - 12:
            x = 12
            y2 += th + 12
        if result.found:
            colour = colours.get(result.query.text, (230, 230, 230))
            cv2.rectangle(out, (x, y2 - th - 4), (x + chip_w, y2 + 4), colour, -1)
            text_colour = (10, 12, 16)
        else:
            colour = (115, 120, 130)
            cv2.rectangle(out, (x, y2 - th - 4), (x + chip_w, y2 + 4), colour, 1)
            text_colour = (210, 210, 210)
        if label_mask is not None:
            mask = label_mask > 0
            yy0 = y2 - th + 1
            xx0 = x + 7
            region = out[yy0 : yy0 + th, xx0 : xx0 + tw]
            if region.shape[:2] == mask.shape[:2]:
                region[mask] = (245, 245, 245)
        else:
            cv2.putText(
                out, label, (x + 7, y2), font, scale, text_colour, thickness, cv2.LINE_AA
            )
        x += chip_w + 8
    if debug and stage_ms:
        pieces = " ".join(f"{k}:{v:.0f}" for k, v in sorted(stage_ms.items())[:8])
        cv2.putText(
            out, pieces, (12, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
            (180, 200, 220), 1, cv2.LINE_AA
        )
    return out
