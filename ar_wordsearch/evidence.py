"""Evidence writing: clean snapshots and JSON sidecars."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Optional

import cv2
import numpy as np

from .types import Frame, Scene


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_snapshot(
    frame: Frame,
    out_dir: str | Path,
    *,
    metadata: Mapping[str, object] | None = None,
    prefix: str = "snapshot",
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}_{_utc_stamp()}_{frame.id:06d}"
    image_path = out / f"{stem}.png"
    if not cv2.imwrite(str(image_path), frame.view):
        raise OSError(f"cannot write snapshot: {image_path}")
    payload = {
        "frame_id": frame.id,
        "arrival_ns": frame.arrival_ns,
        "source_time_s": frame.source_time_s,
        "width": int(frame.view.shape[1]),
        "height": int(frame.view.shape[0]),
        "is_still": frame.is_still,
        "metadata": dict(metadata or {}),
    }
    atomic_write_text(
        out / f"{stem}.json", json.dumps(payload, indent=2, sort_keys=True)
    )
    return image_path


def _git_revision() -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def _paths(result) -> list[dict]:
    return [
        {
            "start": [path.start[0], path.start[1]],
            "direction": list(path.direction) if path.direction else None,
            "cells": [[r, c] for r, c in path.cells],
            "edits": [
                {
                    "cell": [edit.cell[0], edit.cell[1]],
                    "old": edit.old,
                    "new": edit.new,
                    "rank": edit.rank,
                    "loss": edit.loss,
                }
                for edit in path.edits
            ],
            "cost": path.cost,
        }
        for path in result.paths
    ]


class RunRecorder:
    """In-memory frame/result recorder that writes the project evidence schema."""

    def __init__(
        self,
        out_root: str | Path,
        config,
        bank_manifest: Mapping[str, object],
        *,
        source_desc: str,
        resolution: tuple[int, int],
    ) -> None:
        self.run_id = f"run-{_utc_stamp()}"
        self.dir = Path(out_root) / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.bank_manifest = dict(bank_manifest)
        self.source_desc = source_desc
        self.resolution = [int(resolution[0]), int(resolution[1])]
        self.frames: list[dict] = []
        self.snapshots: list[dict] = []
        self.latest_results: list[dict] = []
        self._first_arrival: Optional[int] = None
        self._last_arrival: Optional[int] = None

    def record_frame(self, frame: Frame, scene: Scene, timing, fps: float, full_detection: bool) -> None:
        if self._first_arrival is None:
            self._first_arrival = frame.arrival_ns
        interval = (
            (frame.arrival_ns - self._last_arrival) / 1_000_000.0
            if self._last_arrival is not None
            else 0.0
        )
        self._last_arrival = frame.arrival_ns
        results = [
            {
                "query_id": int(result.query.id),
                "word": result.query.text,
                "status": result.status.value,
                "found": bool(result.found),
                "paths": _paths(result),
            }
            for result in (scene.results or ())
        ]
        self.latest_results = results
        pose = scene.pose
        visibility = scene.visibility
        self.frames.append(
            {
                "id": int(frame.id),
                "arrival_ns": int(frame.arrival_ns),
                "source_time_s": frame.source_time_s,
                "relative_ms": (frame.arrival_ns - self._first_arrival) / 1_000_000.0,
                "interval_ms": interval,
                "state": scene.state.value,
                "epoch": int(scene.epoch),
                "full_detection": bool(full_detection),
                "inliers": int(pose.inliers) if pose else 0,
                "residual_px": float(pose.median_px) if pose else None,
                "visible_fraction": float(visibility.fraction) if visibility else None,
                "hidden_cells": int(np.count_nonzero(visibility.hidden)) if visibility else None,
                "fps": float(fps),
                "message": scene.message,
                "timing": timing.as_dict() if timing is not None else None,
                "results": results,
            }
        )

    def record_snapshot(self, image_path: Path, metadata: Mapping[str, object]) -> None:
        self.snapshots.append(
            {
                "path": str(image_path.relative_to(self.dir))
                if image_path.is_relative_to(self.dir)
                else str(image_path),
                "metadata": dict(metadata),
            }
        )

    def finalize(self, extra: Mapping[str, object] | None = None) -> Path:
        payload = {
            "meta": {
                "schema_version": 1,
                "run_id": self.run_id,
                "date_utc": datetime.now(timezone.utc).isoformat(),
                "os": platform.platform(),
                "python": sys.version,
                "opencv": cv2.__version__,
                "numpy": np.__version__,
                "git_revision": _git_revision(),
                "source": self.source_desc,
                "resolution": self.resolution,
                "target_fps": getattr(self.config, "target_fps", 15.0),
                "config": self.config.as_dict(),
                "bank": self.bank_manifest,
            },
            "frames": self.frames,
            "snapshots": self.snapshots,
            "results": self.latest_results,
            "experiments": dict(extra or {}),
        }
        path = self.dir / "run.json"
        atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True))
        return path

