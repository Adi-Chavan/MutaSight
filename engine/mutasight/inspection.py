"""Inspect one slide: portable metadata JSON plus a bounded RGB preview PNG."""

import hashlib
import json
import platform
import resource
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import openslide
import PIL

from mutasight import __version__
from mutasight.calibration import calibration_from_properties
from mutasight.errors import InspectionError, PreviewUnsupportedError
from mutasight.preview import DEFAULT_MAX_SOURCE_PIXELS, make_preview

_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class InspectionResult:
    json_path: Path
    preview_path: Path | None
    report: dict[str, object]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_slide(
    slide_path: Path,
    out_dir: Path,
    max_source_pixels: int = DEFAULT_MAX_SOURCE_PIXELS,
    level: int | None = None,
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
        stem = slide_path.stem
        level_sizes = list(slide.level_dimensions)
        w0, h0 = level_sizes[0]
        props = dict(slide.properties)

        report: dict[str, object] = {
            "schema_version": 1,
            "slide": {
                "file_name": slide_path.name,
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
                for i, (w, h) in enumerate(level_sizes)
            ],
            "calibration": {k: asdict(v) for k, v in calibration_from_properties(props).items()},
            "properties": props,
            "associated_images": sorted(slide.associated_images.keys()),
            "coordinate_frame": (
                "level 0, origin upper-left, X right, Y down; a preview pixel (i, j) covers the "
                "half-open level-0 rectangle [i*scale_x, (i+1)*scale_x) x "
                "[j*scale_y, (j+1)*scale_y)"
            ),
        }

        preview_path: Path | None = None
        try:
            image, plan = make_preview(slide, max_source_pixels, level)
        except PreviewUnsupportedError as e:
            report["preview"] = {"status": "unsupported", "reason": str(e)}
        else:
            preview_path = out_dir / f"{stem}.preview.png"
            image.save(preview_path)
            report["preview"] = {
                "status": "ok",
                "file_name": preview_path.name,
                "level": plan.level,
                "width": plan.width,
                "height": plan.height,
                "source_pixels": plan.source_pixels,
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
            "mutasight": __version__,
            "python": platform.python_version(),
            "openslide_python": openslide.__version__,
            "openslide_library": openslide.__library_version__,
            "pillow": PIL.__version__,
        },
    }
    json_path = out_dir / f"{stem}.inspection.json"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return InspectionResult(json_path, preview_path, report)
