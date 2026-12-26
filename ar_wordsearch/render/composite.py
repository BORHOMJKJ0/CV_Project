"""Final single-window presentation."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import RenderConfig
from ..metrics import Timing
from ..types import Frame, Scene, State
from .hud import draw_status
from .project import project_layer


def present(
    frame: Frame,
    scene: Scene,
    fps: float,
    timing: Optional[Timing] = None,
    config: RenderConfig | None = None,
    *,
    debug: bool = False,
    word_labels=None,
) -> np.ndarray:
    config = config or RenderConfig()
    view = frame.view
    if (
        scene.state == State.TRACK
        and not getattr(scene, "overlay_suppressed", False)
        and not getattr(scene, "sheet_replaced", False)
        and scene.layer is not None
        and scene.pose is not None
        and scene.pose.valid
        and scene.pose.G is not None
    ):
        view = project_layer(
            view,
            scene.layer,
            scene.pose.G,
            scene.visibility,
            occlusion_dilate_px=config.occlusion_dilate_px,
        )
    stage_ms = timing.stages if timing is not None else None
    return draw_status(
        view,
        scene,
        fps,
        stage_ms,
        config,
        debug=debug,
        word_labels=word_labels,
    )
