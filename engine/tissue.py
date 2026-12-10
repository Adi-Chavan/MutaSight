"""Tissue mask from a bounded slide preview.

    python engine/tissue.py data/fixtures/tumor_002.tif [--annotation data/fixtures/tumor_002.xml]

Glass is nearly colourless, while H&E tissue is stained, so tissue is pixels with enough colour
saturation. Dark but unsaturated pixels (scanner edges, dust) are therefore rejected. The mask
lives on the preview pixel grid, so it carries the preview's transform back to level 0.

Writes to --out-dir (default: data/inspection):
  <name>.tissue_mask.png     0/255 mask on the preview grid
  <name>.tissue_overlay.png  downscaled preview with the tissue outline (and tumor marker)
  <name>.tissue.json         status, parameters, transform, area/workload and retention metrics
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import openslide
from PIL import Image
from shapely.geometry import MultiPoint

from annotations import AnnotationError, load_asap_xml, rasterize_window, tumor_area
from wsi import (
    DEFAULT_MAX_SOURCE_PIXELS,
    InspectionError,
    PreviewUnsupportedError,
    Window,
    make_preview,
    plan_read,
    read_footprint,
)

MIN_SATURATION = 20  # of 255; glass measures about 0 to 10 on the fixtures
CLOSE_PIXELS = 5  # fills tears and gaps narrower than this many preview pixels
MIN_OBJECT_PIXELS = 100  # drops specks smaller than this many preview pixels
# Specimen region: the box around the main tissue pieces. Small pieces entirely outside it are
# scanner-edge or slide-border debris, not specimen. All sizes are in preview pixels.
REGION_MIN_PIXELS = 5000  # a piece this large counts as main tissue (about 0.3 mm2 at 32x)
REGION_MARGIN_PIXELS = 300  # how far past the main tissue a small fragment still counts
OVERLAY_MAX_SIDE = 1400

EXIT_BAD_INPUT = 2
EXIT_PREVIEW_UNSUPPORTED = 3
EXIT_NO_TISSUE = 4


def detect_tissue(
    rgb: np.ndarray,
    min_saturation: int = MIN_SATURATION,
    close_pixels: int = CLOSE_PIXELS,
    min_object_pixels: int = MIN_OBJECT_PIXELS,
    region_min_pixels: int = REGION_MIN_PIXELS,
    region_margin_pixels: int = REGION_MARGIN_PIXELS,
) -> np.ndarray:
    """Boolean tissue mask, same height and width as the uint8 RGB input.

    Pieces of at least `region_min_pixels` are main tissue. A smaller piece is dropped when it
    lies entirely outside the box around the main tissue grown by `region_margin_pixels`.
    `region_min_pixels=0` turns this off, and so does a slide with no main-tissue piece.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected an RGB image of shape (H, W, 3), got {rgb.shape}")
    if rgb.dtype != np.uint8:
        raise ValueError(f"expected uint8 pixels, got {rgb.dtype}")
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    mask = (saturation >= min_saturation).astype(np.uint8)
    if close_pixels > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_pixels, close_pixels))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep[1:] = areas[1:] >= min_object_pixels  # label 0 is background
    main = keep & (areas >= region_min_pixels)
    if region_min_pixels > 0 and main.any():
        x0 = stats[main, cv2.CC_STAT_LEFT].min() - region_margin_pixels
        y0 = stats[main, cv2.CC_STAT_TOP].min() - region_margin_pixels
        x1 = (
            stats[main, cv2.CC_STAT_LEFT] + stats[main, cv2.CC_STAT_WIDTH]
        ).max() + region_margin_pixels
        y1 = (
            stats[main, cv2.CC_STAT_TOP] + stats[main, cv2.CC_STAT_HEIGHT]
        ).max() + region_margin_pixels
        left, top = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
        right, bottom = left + stats[:, cv2.CC_STAT_WIDTH], top + stats[:, cv2.CC_STAT_HEIGHT]
        inside = (left < x1) & (right > x0) & (top < y1) & (bottom > y0)
        keep &= main | inside
    return keep[labels]


def _tumor_retention(annotations, plan, tissue: np.ndarray) -> dict:  # noqa: ANN001
    """How much of the tumor polygon lies on the tissue mask, evaluated on the mask grid."""
    pts = [p for a in annotations for p in a.points]
    minx, miny, maxx, maxy = MultiPoint(pts).bounds
    bounds = (plan.width, plan.height)
    try:
        read = plan_read(Window(minx, miny, maxx, maxy), plan.scale_x, plan.scale_y, bounds)
    except ValueError:
        return {"tumor_pixels_on_mask_grid": 0, "tumor_retained_fraction": None}
    x, y, w, h = read
    footprint = read_footprint(read, plan.scale_x, plan.scale_y)
    tumor = rasterize_window(annotations, footprint, (w, h)).tumor
    n = int(tumor.sum())
    kept = int((tumor & tissue[y : y + h, x : x + w]).sum())
    return {
        "tumor_area_level0_px2": tumor_area(annotations),
        "tumor_pixels_on_mask_grid": n,
        "tumor_retained_fraction": kept / n if n else None,
        "tumor_rejected_pixels_on_mask_grid": n - kept,
    }


def _save_overlay(rgb: np.ndarray, tissue: np.ndarray, annotations, plan, path: Path) -> None:  # noqa: ANN001
    factor = min(1.0, OVERLAY_MAX_SIDE / max(rgb.shape[:2]))
    size = (round(rgb.shape[1] * factor), round(rgb.shape[0] * factor))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(tissue.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(small, contours, -1, (0, 160, 0), 1)
    if annotations:
        pts = [p for a in annotations for p in a.points]
        minx, miny, maxx, maxy = MultiPoint(pts).bounds
        cx = (minx + maxx) / 2 / plan.scale_x * factor
        cy = (miny + maxy) / 2 / plan.scale_y * factor
        cv2.circle(small, (round(cx), round(cy)), 16, (255, 0, 0), 2)  # marks the tumor location
    Image.fromarray(small).save(path)


def process(
    slide_path: Path,
    out_dir: Path,
    annotation_path: Path | None,
    max_source_pixels: int,
) -> tuple[int, dict]:
    start = time.perf_counter()
    annotations = load_asap_xml(annotation_path) if annotation_path else []
    try:
        slide = openslide.OpenSlide(str(slide_path))
    except (openslide.OpenSlideError, OSError) as e:
        raise InspectionError(f"{slide_path.name} is not a supported slide: {e}") from e

    with slide:
        w0, h0 = slide.dimensions
        try:
            image, plan = make_preview(slide, max_source_pixels)
        except PreviewUnsupportedError as e:
            return EXIT_PREVIEW_UNSUPPORTED, {"status": "preview_unsupported", "reason": str(e)}
    rgb = np.asarray(image)
    tissue = detect_tissue(rgb)

    pixel_area = plan.scale_x * plan.scale_y
    total_pixels = plan.width * plan.height
    tissue_pixels = int(tissue.sum())
    count = cv2.connectedComponents(tissue.astype(np.uint8), connectivity=8)[0] - 1
    metrics = {
        "slide_area_level0_px2": total_pixels * pixel_area,
        "tissue_pixels_on_mask_grid": tissue_pixels,
        "tissue_fraction": tissue_pixels / total_pixels,
        "tissue_area_level0_px2": tissue_pixels * pixel_area,
        "rejected_area_level0_px2": (total_pixels - tissue_pixels) * pixel_area,
        "tissue_components": int(count),
    }
    if annotations:
        metrics |= _tumor_retention(annotations, plan, tissue)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = slide_path.stem
    Image.fromarray(tissue.astype(np.uint8) * 255).save(out_dir / f"{stem}.tissue_mask.png")
    _save_overlay(rgb, tissue, annotations, plan, out_dir / f"{stem}.tissue_overlay.png")

    status = "ok" if tissue_pixels else "insufficient_tissue"
    report = {
        "schema_version": 1,
        "status": status,
        "slide": {"file_name": slide_path.name, "width": w0, "height": h0},
        "annotation_file": annotation_path.name if annotation_path else None,
        "parameters": {
            "min_saturation": MIN_SATURATION,
            "close_pixels": CLOSE_PIXELS,
            "min_object_pixels": MIN_OBJECT_PIXELS,
            "region_min_pixels": REGION_MIN_PIXELS,
            "region_margin_pixels": REGION_MARGIN_PIXELS,
            "max_source_pixels": max_source_pixels,
        },
        "mask": {
            "file_name": f"{stem}.tissue_mask.png",
            "level": plan.level,
            "width": plan.width,
            "height": plan.height,
            "transform": {
                "origin_level0": [0.0, 0.0],
                "scale_x": plan.scale_x,
                "scale_y": plan.scale_y,
            },
        },
        "metrics": metrics,
        "run": {
            "elapsed_seconds": time.perf_counter() - start,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        },
    }
    (out_dir / f"{stem}.tissue.json").write_text(json.dumps(report, indent=2) + "\n")
    return (0 if tissue_pixels else EXIT_NO_TISSUE), report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect tissue on a bounded slide preview.")
    parser.add_argument("slide", type=Path)
    parser.add_argument(
        "--annotation", type=Path, default=None, help="ASAP XML, for tumor retention"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/inspection"))
    parser.add_argument("--max-source-pixels", type=int, default=DEFAULT_MAX_SOURCE_PIXELS)
    args = parser.parse_args(argv)
    if not args.slide.is_file():
        print(f"error: {args.slide} does not exist or is not a file", file=sys.stderr)
        return EXIT_BAD_INPUT
    try:
        code, report = process(args.slide, args.out_dir, args.annotation, args.max_source_pixels)
    except (AnnotationError, InspectionError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if code == EXIT_PREVIEW_UNSUPPORTED:
        print(f"error: preview unsupported: {report['reason']}", file=sys.stderr)
    else:
        print(json.dumps(report["metrics"], indent=2))
        if code == EXIT_NO_TISSUE:
            print("error: no tissue found", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
