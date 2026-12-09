"""Check an ASAP annotation against its slide and save overlay images.

    python engine/overlay_annotation.py data/fixtures/tumor_002.tif data/fixtures/tumor_002.xml

Writes, to --out-dir (default: data/inspection):
  <name>.annotation_zoom.png     raw pixels (left) and tumor overlay (right) around the lesion
  <name>.annotation_context.png  the same with much more surrounding tissue
  <name>.annotation_check.json   issues and numbers (areas, tissue content inside vs around)

This shows where the polygon lands. It cannot show that the labelled tissue is tumor.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import openslide
from PIL import Image
from shapely.geometry import MultiPoint

from annotations import (
    AnnotationError,
    check_annotations,
    load_asap_xml,
    rasterize_window,
    tumor_area,
)
from wsi import Window, level_scale, plan_read, read_footprint

MAX_VIEW_PIXELS = 4_000_000


def read_view(slide: openslide.OpenSlide, window: Window):  # noqa: ANN201
    """Read `window` from the finest stored level that fits the pixel cap."""
    sizes = list(slide.level_dimensions)
    for level in range(len(sizes)):
        sx, sy = level_scale(sizes, level)
        rw = plan_read(window, sx, sy, sizes[level])
        if rw[2] * rw[3] <= MAX_VIEW_PIXELS:
            break
    else:
        raise SystemExit("error: no stored level gives a view small enough")
    footprint = read_footprint(rw, sx, sy)
    # read_region takes a level-0 location; exact when the scales are whole numbers, as here
    rgba = slide.read_region((round(footprint.x0), round(footprint.y0)), level, (rw[2], rw[3]))
    return np.asarray(rgba.convert("RGB")), footprint, level, (sx, sy)


def outline(mask: np.ndarray) -> np.ndarray:
    inner = mask.copy()
    inner[1:-1, 1:-1] = (
        mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    )
    inner[0, :] = inner[-1, :] = inner[:, 0] = inner[:, -1] = False
    return mask & ~inner


def render(slide, annotations, bbox: Window, margin: float, path: Path) -> dict:
    full = Window(0, 0, *slide.dimensions)
    window = Window(
        max(full.x0, bbox.x0 - margin),
        max(full.y0, bbox.y0 - margin),
        min(full.x1, bbox.x1 + margin),
        min(full.y1, bbox.y1 + margin),
    )
    image, footprint, level, (sx, sy) = read_view(slide, window)
    h, w = image.shape[:2]
    masks = rasterize_window(annotations, footprint, (w, h))
    shown = image.copy()
    tint = masks.tumor
    shown[tint] = (0.75 * shown[tint] + 0.25 * np.array([255, 0, 0])).astype(np.uint8)
    edge = outline(masks.tumor)
    if edge.any():
        shown[edge] = (255, 0, 0)
    Image.fromarray(np.hstack([image, shown])).save(path)  # left: raw pixels, right: overlay

    # tissue content: inside the polygon vs a ring around it (same view, outside the polygon)
    gray = image.mean(axis=2)
    tissue = gray < 220  # glass is near white
    ring = ~masks.valid_supervision
    return {
        "file": path.name,
        "level": level,
        "view_pixels": [w, h],
        "level0_footprint": [footprint.x0, footprint.y0, footprint.x1, footprint.y1],
        "tumor_pixels": int(masks.tumor.sum()),
        "tumor_area_level0_px2": float(masks.tumor.sum() * sx * sy),
        "fraction_tissue_inside_tumor": float(tissue[masks.tumor].mean()) if tint.any() else None,
        "fraction_tissue_outside_annotation": float(tissue[ring].mean()),
        "mean_gray_inside_tumor": float(gray[masks.tumor].mean()) if tint.any() else None,
        "mean_gray_outside_annotation": float(gray[ring].mean()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Overlay an ASAP annotation on its slide.")
    parser.add_argument("slide", type=Path)
    parser.add_argument("annotation", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("data/inspection"))
    args = parser.parse_args(argv)

    try:
        annotations = load_asap_xml(args.annotation)
        slide = openslide.OpenSlide(str(args.slide))
    except (AnnotationError, openslide.OpenSlideError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    with slide:
        issues = check_annotations(annotations, slide.dimensions)
        pts = [p for a in annotations for p in a.points]
        minx, miny, maxx, maxy = MultiPoint(pts).bounds
        bbox = Window(minx, miny, maxx, maxy)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        stem = args.slide.stem
        polygon_area = tumor_area(annotations)
        views = [
            render(slide, annotations, bbox, 300, args.out_dir / f"{stem}.annotation_zoom.png"),
            render(slide, annotations, bbox, 4000, args.out_dir / f"{stem}.annotation_context.png"),
        ]
        report = {
            "annotation_file": args.annotation.name,
            "slide_file": args.slide.name,
            "annotations": [
                {"name": a.name, "group": a.group, "points": len(a.points)} for a in annotations
            ],
            "issues": issues,
            "bbox_level0": [minx, miny, maxx, maxy],
            "polygon_area_level0_px2": polygon_area,
            "views": views,
        }
    out = args.out_dir / f"{stem}.annotation_check.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
