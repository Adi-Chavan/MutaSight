"""Inspect one whole-slide image.

    python engine/inspect_slide.py data/fixtures/tumor_002.tif

Writes <name>.inspection.json (metadata) and <name>.preview.png (bounded RGB preview) to
--out-dir (default: data/inspection). Shared logic lives in wsi.py.
"""

import argparse
import json
import platform
import resource
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import openslide
import PIL

from wsi import (
    DEFAULT_MAX_SOURCE_PIXELS,
    CalibrationError,
    InspectionError,
    PreviewUnsupportedError,
    calibration_from_properties,
    make_preview,
    resolve_calibration,
    sha256,
)

EXIT_BAD_INPUT = 2
EXIT_PREVIEW_UNSUPPORTED = 3


@dataclass(frozen=True)
class InspectionResult:
    json_path: Path
    preview_path: Path | None
    report: dict


def _resolved_calibration(props: dict[str, str], sizes: list[tuple[int, int]]) -> dict:
    try:
        return {"status": "resolved", **resolve_calibration(props, sizes)}
    except CalibrationError as e:
        return {"status": "unresolved", "reason": str(e)}


def inspect_slide(
    slide_path: Path, out_dir: Path, max_source_pixels: int = DEFAULT_MAX_SOURCE_PIXELS
) -> InspectionResult:
    start = time.perf_counter()
    slide_path = Path(slide_path)
    if not slide_path.is_file():
        raise InspectionError(f"{slide_path} does not exist or is not a file")
    try:
        slide = openslide.OpenSlide(str(slide_path))
    except (openslide.OpenSlideError, OSError) as e:
        raise InspectionError(f"{slide_path.name} is not a supported slide: {e}") from e

    with slide:
        out_dir.mkdir(parents=True, exist_ok=True)
        sizes = list(slide.level_dimensions)
        w0, h0 = sizes[0]
        props = dict(slide.properties)
        report: dict = {
            "schema_version": 1,
            "slide": {
                "file_name": slide_path.name,  # no absolute path, so the report is relocatable
                "size_bytes": slide_path.stat().st_size,
                "sha256": sha256(slide_path),
                "reader_format": slide.detect_format(str(slide_path)),
                "width": w0,
                "height": h0,
            },
            "levels": [
                {
                    "index": i,
                    "width": w,
                    "height": h,
                    "reported_downsample": slide.level_downsamples[i],
                    "derived_downsample_x": w0 / w,
                    "derived_downsample_y": h0 / h,
                }
                for i, (w, h) in enumerate(sizes)
            ],
            "calibration": calibration_from_properties(props),
            "calibration_resolution": _resolved_calibration(props, sizes),
            "properties": props,
            "associated_images": sorted(slide.associated_images.keys()),
            "coordinate_frame": (
                "level 0, origin upper-left, X right, Y down; a preview pixel (i, j) covers the "
                "half-open level-0 rectangle [i*scale_x, (i+1)*scale_x) x "
                "[j*scale_y, (j+1)*scale_y)"
            ),
        }

        preview_path = None
        try:
            image, plan = make_preview(slide, max_source_pixels)
        except PreviewUnsupportedError as e:
            report["preview"] = {"status": "unsupported", "reason": str(e)}
        else:
            preview_path = out_dir / f"{slide_path.stem}.preview.png"
            image.save(preview_path)
            report["preview"] = {
                "status": "ok",
                "file_name": preview_path.name,
                "level": plan.level,
                "width": plan.width,
                "height": plan.height,
                "source_pixels": plan.width * plan.height,
                "transform": {
                    "origin_level0": [0.0, 0.0],
                    "scale_x": plan.scale_x,
                    "scale_y": plan.scale_y,
                },
            }

    report["run"] = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "elapsed_seconds": time.perf_counter() - start,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,  # Linux: KiB
        "max_source_pixels": max_source_pixels,
        "software": {
            "python": platform.python_version(),
            "openslide_python": openslide.__version__,
            "openslide_library": openslide.__library_version__,
            "pillow": PIL.__version__,
        },
    }
    json_path = out_dir / f"{slide_path.stem}.inspection.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return InspectionResult(json_path, preview_path, report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write slide metadata JSON and a preview PNG.")
    parser.add_argument("slide", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("data/inspection"))
    parser.add_argument(
        "--max-source-pixels",
        type=int,
        default=DEFAULT_MAX_SOURCE_PIXELS,
        help="refuse to read a preview level with more pixels than this (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    try:
        result = inspect_slide(args.slide, args.out_dir, args.max_source_pixels)
    except InspectionError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT

    print(result.json_path)
    if result.preview_path is None:
        print(f"error: preview unsupported: {result.report['preview']['reason']}", file=sys.stderr)
        return EXIT_PREVIEW_UNSUPPORTED
    print(result.preview_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
