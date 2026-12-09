"""Command line entry point: ``python -m mutasight inspect SLIDE --out-dir DIR``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from mutasight.errors import InspectionError
from mutasight.inspection import inspect_slide
from mutasight.preview import DEFAULT_MAX_SOURCE_PIXELS

EXIT_OK = 0
EXIT_BAD_INPUT = 2
EXIT_PREVIEW_UNSUPPORTED = 3


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mutasight")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inspect", help="write slide metadata JSON and a bounded preview PNG")
    p.add_argument("slide", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--max-source-pixels",
        type=int,
        default=DEFAULT_MAX_SOURCE_PIXELS,
        help="refuse to read a preview level with more pixels than this (default: %(default)s)",
    )
    p.add_argument(
        "--level", type=int, default=None, help="stored level (default: finest that fits)"
    )
    args = parser.parse_args(argv)

    try:
        result = inspect_slide(args.slide, args.out_dir, args.max_source_pixels, args.level)
    except InspectionError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT

    print(result.json_path)
    if result.preview_path is None:
        reason = result.report["preview"]["reason"]  # type: ignore[index]
        print(f"error: preview unsupported: {reason}", file=sys.stderr)
        return EXIT_PREVIEW_UNSUPPORTED
    print(result.preview_path)
    return EXIT_OK
