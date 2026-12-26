"""Application loop and command-line integration."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import AppConfig
from .evidence import RunRecorder, save_snapshot
from .hold import ResultHold
from .metrics import FpsMeter, StageTimer, now_ns
from .preprocess import prepare
from .reader.arabic import load_atlas, word_mask
from .reader.templates import load_or_build_bank
from .render.composite import present
from .source import FrameSource, SourceError
from .tracking.session import Session
from .types import Scene, State
from .words import WordListError, load_words

WINDOW = "AR Word Search"


def _window_key(key: int) -> int:
    return key & 0xFF


def run(config: AppConfig) -> int:
    # Live presentation/tracking runs the heavy final orientation/solve/layer
    # step on a worker thread so the next camera frame is tracked immediately.
    config = replace(config, async_finalize=True)
    try:
        queries = load_words(config.words_path, language=config.language)
    except WordListError as exc:
        print(f"word list error: {exc}", file=sys.stderr)
        return 2
    try:
        if config.language == "ar":
            atlas = load_atlas(config.bank_path)
            bank = atlas.body_bank
        else:
            atlas = None
            bank = load_or_build_bank(config.bank_path, config.reader)
    except Exception as exc:
        print(f"template bank error: {exc}", file=sys.stderr)
        return 2
    word_labels = (
        {q.text: word_mask(q.text, atlas, height=18) for q in queries}
        if atlas is not None
        else None
    )

    source = FrameSource(config.source.source, config.source)
    try:
        source.open()
    except SourceError as exc:
        print(f"source error: {exc}", file=sys.stderr)
        return 3

    session = Session(queries, bank, config, atlas=atlas)
    fps_meter = FpsMeter(30)
    paused = False
    debug = config.debug
    last_output: Optional[np.ndarray] = None
    result_hold: ResultHold[Scene] = ResultHold(
        config.hold_motion_threshold,
        max_hold_frames=config.hold_max_frames,
        content_diff_threshold=config.hold_content_diff,
        content_min_pixels=config.hold_content_min_pixels,
    )
    timings: list[dict] = []
    presentation_times: list[int] = []
    benchmark_checked = False
    recorder: Optional[RunRecorder] = None
    started = time.perf_counter()
    try:
        while True:
            if paused:
                key = _window_key(cv2.waitKey(30))
                if key in (27, ord("q")):
                    break
                if key == ord(" "):
                    paused = False
                elif key == ord("d"):
                    debug = not debug
                elif last_output is not None:
                    cv2.imshow(WINDOW, last_output)
                continue
            frame = source.read()
            if frame is None:
                if source.kind in ("camera", "phone"):
                    cv2.waitKey(1)
                    continue
                break
            if config.benchmark and not benchmark_checked:
                benchmark_checked = True
                if source.kind in ("camera", "phone") and (
                    frame.view.shape[1], frame.view.shape[0]
                ) != (1280, 720):
                    print(
                        "benchmark mode requires a 1280x720 camera or phone stream; got "
                        f"{frame.view.shape[1]}x{frame.view.shape[0]}",
                        file=sys.stderr,
                    )
                    return 3
            timer = StageTimer(frame.id)
            with timer.stage("prepare"):
                prep = prepare(frame.view, config.preprocess.preview_max_side)
            with timer.stage("session"):
                if frame.is_still:
                    scene = session.process_still(frame, prep)
                else:
                    scene = session.step(frame, prep)
            for stage_name, stage_value in session.last_stage_ms.items():
                timer.timing.stages[stage_name] = stage_value
                timer.timing.executed[stage_name] = True
            display_scene = scene
            if config.display and config.hold_last_result and not frame.is_still:
                invalidated = bool(getattr(scene, "overlay_suppressed", False)) or bool(
                    getattr(scene, "sheet_replaced", False)
                )
                tracked = (
                    scene.state == State.TRACK
                    and not invalidated
                    and scene.layer is not None
                    and scene.pose is not None
                    and scene.pose.valid
                    and scene.results is not None
                )
                if invalidated:
                    result_hold.clear()
                held = result_hold.update(scene, frame.view, tracked=tracked)
                if held is not None:
                    display_scene = replace(held, message="holding last result")
            fps_meter.tick(now_ns())
            if config.benchmark and recorder is None:
                recorder = RunRecorder(
                    config.out_dir,
                    config,
                    bank.manifest,
                    source_desc=source.describe(),
                    resolution=(frame.view.shape[1], frame.view.shape[0]),
                )
            with timer.stage("render"):
                output = present(
                    frame,
                    display_scene,
                    fps_meter.fps,
                    timer.timing,
                    config.render,
                    debug=debug,
                    word_labels=word_labels,
                )
            timing = timer.finish()
            presentation_times.append(now_ns())
            if recorder is not None:
                recorder.record_frame(
                    frame,
                    scene,
                    timing,
                    fps_meter.fps,
                    session.last_frame_full_detection,
                )
            if config.display:
                cv2.imshow(WINDOW, output)
                last_output = output
            if config.benchmark:
                timings.append(timing.as_dict())
            if config.display:
                delay = 1 if config.benchmark else (0 if frame.is_still else 1)
                key = _window_key(cv2.waitKey(delay))
            else:
                key = -1
            if key in (27, ord("q")):
                break
            if key == ord(" "):
                paused = True
            elif key == ord("s"):
                try:
                    metadata = {
                        "state": scene.state.value,
                        "words": [q.text for q in queries],
                        "fps": fps_meter.fps,
                    }
                    snap_dir = (
                        recorder.dir / "snapshots"
                        if recorder is not None
                        else Path(config.out_dir) / "snapshots"
                    )
                    path = save_snapshot(frame, snap_dir, metadata=metadata)
                    if recorder is not None:
                        recorder.record_snapshot(path, metadata)
                    print(f"snapshot: {path}")
                except OSError as exc:
                    print(f"snapshot error: {exc}", file=sys.stderr)
            elif key == ord("r"):
                session.reset()
                fps_meter.reset()
                result_hold.clear()
                print("session reset")
            elif key == ord("d"):
                debug = not debug
            elif key == ord("n"):
                if session.cycle_paths():
                    print("next path alternative")
                    if config.display:
                        output = present(
                            frame,
                            session.scene,
                            fps_meter.fps,
                            timing,
                            config.render,
                            debug=debug,
                            word_labels=word_labels,
                        )
                        cv2.imshow(WINDOW, output)
                        last_output = output
    except SourceError as exc:
        print(f"source error: {exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        if config.display:
            cv2.destroyAllWindows()

    if config.benchmark and timings:
        elapsed = max(1e-9, time.perf_counter() - started)
        intervals = [
            (b - a) / 1_000_000.0
            for a, b in zip(presentation_times, presentation_times[1:])
            if b > a
        ]
        presented_fps = (
            1000.0 / _median(intervals) if intervals and _median(intervals) > 0 else 0.0
        )
        summary = {
            "frames": len(timings),
            "elapsed_s": elapsed,
            "average_fps": len(timings) / elapsed,
            "median_presented_fps": presented_fps,
            "presented_intervals_ms": intervals,
            "median_total_ms": _median(
                [t["total_ms"] for t in timings if t.get("total_ms")]
            ),
            "timings": timings,
            "config": config.as_dict(),
            "bank": bank.manifest,
        }
        out = Path(config.out_dir) / "benchmark.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        print(f"benchmark written: {out}")
        if recorder is not None:
            run_path = recorder.finalize({"benchmark": summary})
            print(f"run evidence written: {run_path}")
    elif recorder is not None:
        run_path = recorder.finalize({})
        print(f"run evidence written: {run_path}")
    return 0


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return float((ordered[mid - 1] + ordered[mid]) / 2.0)
