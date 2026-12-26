"""Unified camera / phone-stream / video / image-folder source with a capture thread."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import SourceConfig
from .metrics import now_ns
from .preprocess import to_bgr
from .types import Frame

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".webp"}


def is_network_url(spec: str) -> bool:
    return spec.strip().lower().startswith(
        ("http://", "https://", "rtsp://", "rtmp://")
    )


def normalize_rotation(degrees: int | str) -> int:
    """Return clockwise rotation in {0, 90, 180, 270} or raise ValueError."""
    try:
        value = int(degrees) % 360
    except (TypeError, ValueError) as exc:
        raise ValueError("rotation must be one of 0, 90, 180 or 270 degrees") from exc
    if value not in (0, 90, 180, 270):
        raise ValueError("rotation must be one of 0, 90, 180 or 270 degrees")
    return value


def orient_image(image: np.ndarray, rotate: int = 0, mirror: bool = False) -> np.ndarray:
    """Apply the configured camera rotation (clockwise) and horizontal mirror."""
    degrees = normalize_rotation(rotate)
    view = image
    if degrees == 90:
        view = cv2.rotate(view, cv2.ROTATE_90_CLOCKWISE)
    elif degrees == 180:
        view = cv2.rotate(view, cv2.ROTATE_180)
    elif degrees == 270:
        view = cv2.rotate(view, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if mirror:
        view = cv2.flip(view, 1)
    return view


class SourceError(RuntimeError):
    """Raised when a source cannot be opened or read."""


def _natural_key(path: Path) -> tuple:
    parts = re.split(r"(\d+)", path.name.lower())
    return tuple(int(part) if part.isdigit() else part for part in parts)


def _normalize_sample_dtype(raw: np.ndarray) -> np.ndarray:
    """Return an 8-bit image, scaling uint16 and rejecting other depths."""
    if raw.dtype == np.uint8:
        return raw
    if raw.dtype == np.uint16:
        return (raw // 257).astype(np.uint8)
    raise SourceError(f"unsupported image sample type: {raw.dtype}")


class FrameSource:
    """One interface for a camera, a phone/network stream, a video file or a folder of still images.

    Cameras and network streams are read on a background thread into a
    capacity-one latest-frame slot, so the display loop never blocks on a slow
    frame.  Files and folders are read synchronously and preserve their order.
    """

    def __init__(self, spec: str, config: SourceConfig | None = None) -> None:
        self.spec = str(spec)
        self.config = config or SourceConfig(source=str(spec))
        self.rotate = normalize_rotation(self.config.rotate)
        self.kind: str | None = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._paths: list[Path] = []
        self._index = 0
        self._frame_id = 0
        self._started_ns = 0
        self._video_fps = 30.0
        self._video_frame_index = 0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._condition = threading.Condition()
        self._latest: Optional[Frame] = None
        self._latest_seq = 0
        self._returned_seq = 0
        self._thread_error: Optional[str] = None
        self._open = False
        self._camera_index: Optional[int] = None
        self._stream_url: Optional[str] = None
        self.width = 0
        self.height = 0

    # ------------------------------------------------------------------ open
    def open(self) -> None:
        if self._open:
            return
        self._started_ns = now_ns()
        if self.spec.isdigit():
            self.kind = "camera"
            self._open_camera(int(self.spec))
        elif is_network_url(self.spec):
            self.kind = "phone"
            self._open_stream(self.spec.strip())
        else:
            path = Path(self.spec)
            if path.is_dir():
                self.kind = "folder"
                self._open_folder(path)
            elif path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES:
                self.kind = "image"
                self._paths = [path]
            elif path.is_file():
                self.kind = "video"
                self._open_video(path)
            else:
                raise SourceError(f"source not found: {self.spec}")
        self._open = True

    def _open_camera(self, index: int) -> None:
        self._camera_index = index
        cap = self._open_camera_capture(index)
        ok, raw = cap.read()
        if not ok or raw is None:
            cap.release()
            raise SourceError("camera opened but no frame could be decoded")
        self._cap = cap
        self.width = int(raw.shape[1])
        self.height = int(raw.shape[0])
        self._video_fps = float(cap.get(cv2.CAP_PROP_FPS) or self.config.camera_fps)
        self._thread = threading.Thread(
            target=self._camera_loop, name="ar-wordsearch-capture", daemon=True
        )
        self._thread.start()

    def _open_camera_capture(self, index: int) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise SourceError(f"cannot open camera index {index}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.target_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.target_height)
        cap.set(cv2.CAP_PROP_FPS, self.config.camera_fps)
        return cap

    def _open_url_capture(self, url: str) -> cv2.VideoCapture:
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            self.config.stream_open_timeout_ms,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            self.config.stream_read_timeout_ms,
        ]
        try:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)
        except cv2.error as exc:
            raise SourceError(f"cannot open phone/network stream: {url}") from exc
        if not cap.isOpened():
            cap.release()
            raise SourceError(f"cannot open phone/network stream: {url}")
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except cv2.error:
            pass
        return cap

    def _open_stream(self, url: str) -> None:
        self._stream_url = url
        cap = self._open_url_capture(url)
        ok, raw = cap.read()
        if not ok or raw is None:
            cap.release()
            raise SourceError(f"stream opened but no frame was decoded: {url}")
        self._cap = cap
        self.width = int(raw.shape[1])
        self.height = int(raw.shape[0])
        self._thread = threading.Thread(
            target=self._camera_loop, name="ar-wordsearch-capture", daemon=True
        )
        self._thread.start()

    def _reopen_capture(self) -> cv2.VideoCapture:
        if self._stream_url is not None:
            return self._open_url_capture(self._stream_url)
        index = self._camera_index if self._camera_index is not None else 0
        return self._open_camera_capture(index)

    def _open_video(self, path: Path) -> None:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise SourceError(f"cannot open video: {path}")
        ok, raw = cap.read()
        if not ok or raw is None:
            cap.release()
            raise SourceError(f"video has no decodable frames: {path}")
        self._cap = cap
        self._video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self._video_fps = self._video_fps if self._video_fps > 0 else 30.0
        self.width = int(raw.shape[1])
        self.height = int(raw.shape[0])
        # Rewind so read() returns the first frame.
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._video_frame_index = 0

    def _open_folder(self, path: Path) -> None:
        paths = [
            p
            for p in path.iterdir()
            if p.is_file()
            and p.suffix.lower() in _IMAGE_SUFFIXES
            and not p.stem.lower().endswith("_solution")
        ]
        paths.sort(key=_natural_key)
        if not paths:
            raise SourceError(f"image folder is empty: {path}")
        self._paths = paths

    # ------------------------------------------------------------------ read
    def read(self) -> Optional[Frame]:
        if not self._open:
            raise SourceError("source is not open")
        if self.kind in ("camera", "phone"):
            return self._read_camera()
        if self.kind in ("folder", "image"):
            return self._read_folder()
        return self._read_video()

    def _read_folder(self) -> Optional[Frame]:
        if self._index >= len(self._paths):
            return None
        path = self._paths[self._index]
        self._index += 1
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise SourceError(f"cannot decode image: {path}")
        raw = to_bgr(raw)
        return self._make_frame(raw, source_time_s=None, is_still=True)

    def _read_video(self) -> Optional[Frame]:
        assert self._cap is not None
        ok, raw = self._cap.read()
        if not ok or raw is None:
            return None
        self._video_frame_index += 1
        pos_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        source_time = pos_ms / 1000.0 if pos_ms > 0 else (
            (self._video_frame_index - 1) / self._video_fps
        )
        return self._make_frame(raw, source_time_s=source_time, is_still=False)

    def _read_camera(self) -> Optional[Frame]:
        with self._condition:
            # A terminal capture error with no unread frame must surface even
            # if an already-consumed frame is still cached.
            terminal = self._thread_error is not None and (
                self._latest is None or self._latest_seq <= self._returned_seq
            )
            if terminal:
                raise SourceError(self._thread_error)
            if self._latest is None:
                self._condition.wait(timeout=2.0)
            if self._latest is None:
                if self._thread_error is not None:
                    raise SourceError(self._thread_error)
                return None
            if self._latest_seq <= self._returned_seq:
                # Wait briefly for the next camera frame; do not duplicate a
                # frame into the timing counter.
                if self._thread_error is not None:
                    raise SourceError(self._thread_error)
                self._condition.wait(timeout=0.2)
            if self._thread_error is not None and self._latest_seq <= self._returned_seq:
                raise SourceError(self._thread_error)
            if self._latest is None:
                return None
            if self._latest_seq <= self._returned_seq:
                return None
            self._returned_seq = self._latest_seq
            return self._latest

    def _camera_loop(self) -> None:
        cap = self._cap
        assert cap is not None
        failures = 0
        while not self._stop.is_set():
            ok, raw = cap.read()
            if ok and raw is not None:
                failures = 0
                frame = self._make_frame(raw, source_time_s=None, is_still=False)
                with self._condition:
                    self._latest = frame
                    self._latest_seq += 1
                    self._condition.notify_all()
                continue

            failures += 1
            if failures <= self.config.camera_retries:
                time.sleep(self.config.camera_retry_delay_ms / 1000.0)
                continue

            # The camera stopped delivering.  Release and try to reopen it
            # without tearing down the whole application.
            cap.release()
            reopened = False
            for _ in range(self.config.reopen_attempts):
                if self._stop.is_set():
                    break
                time.sleep(self.config.reopen_delay_ms / 1000.0)
                try:
                    candidate = self._reopen_capture()
                except SourceError:
                    continue
                ok2, raw2 = candidate.read()
                if ok2 and raw2 is not None:
                    cap = candidate
                    self._cap = candidate
                    self.width = int(raw2.shape[1])
                    self.height = int(raw2.shape[0])
                    failures = 0
                    reopened = True
                    frame = self._make_frame(raw2, source_time_s=None, is_still=False)
                    with self._condition:
                        self._latest = frame
                        self._latest_seq += 1
                        self._condition.notify_all()
                    break
                candidate.release()
            if not reopened:
                label = "phone stream" if self.kind == "phone" else "camera"
                with self._condition:
                    self._thread_error = f"{label} stopped delivering frames after retries"
                    self._condition.notify_all()
                return

    def _make_frame(
        self, raw: np.ndarray, *, source_time_s: Optional[float], is_still: bool
    ) -> Frame:
        raw = _normalize_sample_dtype(raw)
        self._frame_id += 1
        view = orient_image(raw, self.rotate, self.config.mirror)
        self.width = int(view.shape[1])
        self.height = int(view.shape[0])
        return Frame(
            id=self._frame_id,
            raw=raw,
            view=view,
            arrival_ns=now_ns(),
            source_time_s=source_time_s,
            is_still=is_still,
        )

    # ----------------------------------------------------------------- close
    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            with self._condition:
                self._condition.notify_all()
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._open = False

    def __enter__(self) -> "FrameSource":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def is_open(self) -> bool:
        return self._open

    @property
    def frame_count(self) -> int:
        return self._frame_id

    def describe(self) -> str:
        if self.kind == "camera":
            return f"camera {self.spec}"
        if self.kind == "phone":
            return f"phone stream {self.spec}"
        if self.kind == "folder":
            return f"folder {self.spec} ({len(self._paths)} images)"
        if self.kind == "image":
            return f"image {self.spec}"
        return f"video {self.spec}"
