"""Inspect one whole-slide image.

    python engine/inspect_slide.py data/fixtures/tumor_002.tif

Writes <name>.inspection.json (metadata) and <name>.preview.png (bounded RGB preview) to
--out-dir (default: data/inspection).

Level-0 frame: upper-left origin, X right, Y down. A preview pixel (i, j) covers the half-open
level-0 rectangle [i*scale_x, (i+1)*scale_x) x [j*scale_y, (j+1)*scale_y).
"""

import argparse
import hashlib
import json
import math
import platform
import resource
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import openslide
import PIL
from PIL import Image

# A read holds RGBA (4 B/px) plus an RGB copy (3 B/px) before PNG encoding, so peak memory is
# roughly 8 B per source pixel. 25M pixels keeps that near 200 MB.
DEFAULT_MAX_SOURCE_PIXELS = 25_000_000
CALIBRATION_REL_TOLERANCE = 1e-4  # candidate spacings within 0.01% count as agreeing

EXIT_BAD_INPUT = 2
EXIT_PREVIEW_UNSUPPORTED = 3


class InspectionError(Exception):
    """The file cannot be inspected at all (missing, unreadable or unsupported)."""


class PreviewUnsupportedError(Exception):
    """A preview cannot be produced within the requested limits."""


# --- calibration -----------------------------------------------------------------------------


def _positive_float(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def calibration_from_properties(props: dict[str, str]) -> dict[str, dict]:
    """Per-axis microns per pixel. Reported only if every known source agrees.

    status is one of reported, unavailable, invalid, conflicting. Magnification is never used.
    """
    valid: dict[str, list[dict]] = {"x": [], "y": []}
    bad: dict[str, bool] = {"x": False, "y": False}

    for axis in "xy":
        key = f"openslide.mpp-{axis}"
        if key in props:
            value = _positive_float(props[key])
            if value is None:
                bad[axis] = True
            else:
                valid[axis].append({"source": key, "um_per_pixel": value})

    # DICOM PixelSpacing is in millimetres, listed as (row spacing = Y, column spacing = X).
    dicom_keys = (
        "philips.DICOM_PIXEL_SPACING",
        "philips.PIIM_PIXEL_DATA_REPRESENTATION_SEQUENCE[0].DICOM_PIXEL_SPACING",
    )
    for key in dicom_keys:
        if key not in props:
            continue
        parts = props[key].replace('"', " ").split()
        row, col = (_positive_float(p) for p in parts) if len(parts) == 2 else (None, None)
        if row is None or col is None:
            bad["x"] = bad["y"] = True
        else:
            valid["x"].append({"source": key, "um_per_pixel": col * 1000})
            valid["y"].append({"source": key, "um_per_pixel": row * 1000})

    result = {}
    for axis in "xy":
        sources = valid[axis]
        if not sources:
            status = "invalid" if bad[axis] else "unavailable"
            result[axis] = {"status": status, "um_per_pixel": None, "sources": []}
            continue
        first = sources[0]["um_per_pixel"]
        agree = all(
            math.isclose(s["um_per_pixel"], first, rel_tol=CALIBRATION_REL_TOLERANCE)
            for s in sources
        )
        result[axis] = {
            "status": "reported" if agree else "conflicting",
            "um_per_pixel": first if agree else None,
            "sources": sources,
        }
    return result


# --- preview ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class PreviewPlan:
    level: int
    width: int
    height: int
    scale_x: float  # level-0 pixels per preview pixel
    scale_y: float

    def to_level0(self, x: float, y: float) -> tuple[float, float]:
        return x * self.scale_x, y * self.scale_y

    def from_level0(self, x: float, y: float) -> tuple[float, float]:
        return x / self.scale_x, y / self.scale_y


def plan_preview(
    level_sizes: list[tuple[int, int]],
    max_source_pixels: int = DEFAULT_MAX_SOURCE_PIXELS,
    level: int | None = None,
) -> PreviewPlan:
    """Pick the stored level to read. Raises PreviewUnsupportedError before any pixel is read."""
    if max_source_pixels <= 0:
        raise PreviewUnsupportedError("max_source_pixels must be positive")
    if level is None:  # finest level that fits the cap
        level = next(
            (i for i, (w, h) in enumerate(level_sizes) if w * h <= max_source_pixels), None
        )
        if level is None:
            w, h = level_sizes[-1]
            raise PreviewUnsupportedError(
                f"even the smallest level ({w}x{h} = {w * h} pixels) exceeds the "
                f"source-pixel limit of {max_source_pixels}"
            )
    if not 0 <= level < len(level_sizes):
        raise PreviewUnsupportedError(f"level {level} does not exist ({len(level_sizes)} levels)")
    w, h = level_sizes[level]
    if w * h > max_source_pixels:
        raise PreviewUnsupportedError(
            f"level {level} ({w}x{h} = {w * h} pixels) exceeds the source-pixel limit "
            f"of {max_source_pixels}"
        )
    w0, h0 = level_sizes[0]
    return PreviewPlan(level, w, h, w0 / w, h0 / h)


def make_preview(
    slide, max_source_pixels: int = DEFAULT_MAX_SOURCE_PIXELS
) -> tuple[Image.Image, PreviewPlan]:
    plan = plan_preview(slide.level_dimensions, max_source_pixels)
    rgba = slide.read_region((0, 0), plan.level, (plan.width, plan.height))
    rgb = Image.new("RGB", rgba.size, (255, 255, 255))  # unscanned (transparent) area is white
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    return rgb, plan


# --- inspection ------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class InspectionResult:
    json_path: Path
    preview_path: Path | None
    report: dict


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
                "sha256": _sha256(slide_path),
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
