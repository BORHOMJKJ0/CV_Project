"""Command-line entry point: python -m ar_wordsearch --source 0 --words words.txt."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from .app import run
from .config import AppConfig, SourceConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ar_wordsearch",
        description="Real-time AR word-search solver (classical computer vision).",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="camera index, video/image path, image folder or phone stream URL",
    )
    parser.add_argument(
        "--phone",
        nargs="?",
        const="",
        default=None,
        metavar="ADDRESS",
        help=(
            "use an Android phone camera; no ADDRESS opens the setup/preview "
            "dialog, ADDRESS connects directly (IP[:port] or MJPEG/RTSP URL)"
        ),
    )
    parser.add_argument("--words", default="words.txt", help="UTF-8 word list, one word per line")
    parser.add_argument("--mirror", action="store_true", help="flip a mirrored webcam once")
    parser.add_argument(
        "--rotate",
        type=int,
        default=0,
        choices=(0, 90, 180, 270),
        help="rotate every camera/phone frame clockwise by 0, 90, 180 or 270 degrees",
    )
    parser.add_argument(
        "--max-gap-ms",
        type=int,
        default=None,
        help=(
            "live camera/phone frame-gap tolerance in milliseconds "
            "(default 1500); increase if the app keeps returning to SEARCH"
        ),
    )
    parser.add_argument("--debug", action="store_true", help="show debug overlays")
    parser.add_argument("--language", default="en", choices=("en", "ar"))
    parser.add_argument("--mode", default="straight", choices=("straight", "free"))
    parser.add_argument("--benchmark", action="store_true", help="write a benchmark run")
    parser.add_argument("--no-display", action="store_true", help="run without an OpenCV window")
    parser.add_argument("--out", default="evidence", help="evidence output directory")
    parser.add_argument("--bank", default=None, help="template bank .npz path")
    parser.add_argument(
        "--extras",
        default="",
        help="comma-separated optional switches: pitch,chamfer,focus,fb,euro",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> AppConfig:
    extras = tuple(
        item.strip()
        for item in str(args.extras).split(",")
        if item.strip()
    )
    bank_path = args.bank or (
        "assets/ar/arabic_atlas.npz" if args.language == "ar" else "assets/en/bank.npz"
    )
    source_config = SourceConfig(
        source=args.source,
        mirror=bool(args.mirror),
        rotate=int(args.rotate),
    )
    if args.max_gap_ms is not None:
        source_config = replace(
            source_config, max_gap_ms=max(1, int(args.max_gap_ms))
        )
    config = AppConfig(
        source=source_config,
        words_path=args.words,
        bank_path=bank_path,
        language=args.language,
        mode=args.mode,
        debug=bool(args.debug),
        benchmark=bool(args.benchmark),
        display=not bool(args.no_display),
        out_dir=args.out,
        extras=extras,
    )
    return config


def _open_phone_setup() -> str | None:
    """Show the desktop setup/preview dialog and return the chosen URL."""
    from .phone_setup import run_phone_setup

    try:
        return run_phone_setup()
    except Exception as exc:  # tkinter/display failures are reported cleanly.
        print(f"phone setup error: {exc}", file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.phone is not None:
        address = str(args.phone).strip()
        if address:
            from .phone_setup import normalize_phone_url

            try:
                args.source = normalize_phone_url(address)
            except ValueError as exc:
                print(f"phone error: {exc}", file=sys.stderr)
                return 2
        else:
            url = _open_phone_setup()
            if url is None:
                print("phone setup cancelled", file=sys.stderr)
                return 0
            args.source = url
    config = config_from_args(args)
    return run(config)


if __name__ == "__main__":
    raise SystemExit(main())
