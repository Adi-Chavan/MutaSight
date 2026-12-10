"""Deterministic tile grid on the level-0 frame, tissue filtering, tumor retention, and
physically aligned multi-scale reads.

    python engine/tiling.py data/fixtures/tumor_002.tif --annotation data/fixtures/tumor_002.xml

Everything is expressed in level-0 pixels and micrometres, using the per-axis calibration
resolved by `wsi.resolve_calibration`. A tile is a footprint, not a stored image: the grid says
where tiles are, and `read_view` produces the pixels of any scale for a tile on demand.

Conventions
- Grid cell (i, j) starts at (i * step_x, j * step_y), where step = stride * scale / um_per_pixel.
  It is multiplied from the index so coordinates never drift.
- Every scale of a tile shares the tile's centre. Each view has the same number of output pixels
  and a field of view of tile_size * scale micrometres.
- Area outside the slide is padding: white pixels with `valid` False. Unscanned (transparent)
  pixels inside the slide are white too but stay valid, as in the preview.
"""

import argparse
import csv
import json
import math
import platform
import resource
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import openslide
import shapely
from PIL import Image

from annotations import AnnotationError, load_asap_xml, tumor_lesions
from tissue import (
    CLOSE_PIXELS,
    MIN_OBJECT_PIXELS,
    MIN_SATURATION,
    REGION_MARGIN_PIXELS,
    REGION_MIN_PIXELS,
    detect_tissue,
)
from wsi import (
    CALIBRATION_REL_TOLERANCE,
    DEFAULT_MAX_SOURCE_PIXELS,
    EPS,
    CalibrationError,
    InspectionError,
    PreviewUnsupportedError,
    Window,
    level_scale,
    make_preview,
    resolve_calibration,
)

DEFAULT_MAX_READ_PIXELS = 16_000_000
BOUNDARY_POLICIES = ("pad", "drop")

# Provisional defaults (docs/decisions.md: final tile size, scales, stride and thresholds are
# deferred until measured). 0.5 um/px is about 20x, then 4x steps of context.
DEFAULT_TILE_SIZE = 256
DEFAULT_SCALES = "0.5,2,8"
DEFAULT_MIN_TISSUE = 0.1
DEFAULT_READ_TILES = "64"
OVERLAY_MAX_SIDE = 1400

EXIT_BAD_INPUT = 2
EXIT_PREVIEW_UNSUPPORTED = 3
EXIT_NO_TILES = 4
EXIT_CALIBRATION = 5


# --- grid ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    slide_size: tuple[int, int]
    um_per_pixel: tuple[float, float]  # level-0 spacing per axis
    tile_size: int  # output pixels per side
    stride: int  # output pixels between tile origins
    scale_um: float  # spacing of the primary scale
    footprint: tuple[float, float]  # tile size in level-0 pixels
    step: tuple[float, float]  # stride in level-0 pixels
    nx: int
    ny: int

    def window(self, i: int, j: int) -> Window:
        x0, y0 = i * self.step[0], j * self.step[1]
        return Window(x0, y0, x0 + self.footprint[0], y0 + self.footprint[1])

    def center(self, i: int, j: int) -> tuple[float, float]:
        w = self.window(i, j)
        return (w.x0 + w.x1) / 2, (w.y0 + w.y1) / 2

    def fov(self, scale_um: float) -> tuple[float, float]:
        """Level-0 pixels spanned by a view of this grid's tile size at another scale."""
        return (
            self.tile_size * scale_um / self.um_per_pixel[0],
            self.tile_size * scale_um / self.um_per_pixel[1],
        )


def make_grid(
    slide_size: tuple[int, int],
    um_per_pixel: tuple[float, float],
    tile_size: int,
    stride: int,
    scale_um: float,
) -> Grid:
    if tile_size <= 0 or stride <= 0:
        raise ValueError(f"tile size and stride must be positive, got {tile_size} and {stride}")
    for v in (*um_per_pixel, scale_um):
        if not (math.isfinite(v) and v > 0):
            raise ValueError(
                f"spacings must be positive and finite, got {um_per_pixel}, {scale_um}"
            )
    footprint = (tile_size * scale_um / um_per_pixel[0], tile_size * scale_um / um_per_pixel[1])
    step = (stride * scale_um / um_per_pixel[0], stride * scale_um / um_per_pixel[1])
    w0, h0 = slide_size
    nx = math.ceil(w0 / step[0] - EPS)  # every cell that starts inside the slide
    ny = math.ceil(h0 / step[1] - EPS)
    return Grid(slide_size, um_per_pixel, tile_size, stride, scale_um, footprint, step, nx, ny)


def _starts(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    return np.arange(grid.nx) * grid.step[0], np.arange(grid.ny) * grid.step[1]


def in_bounds_fractions(grid: Grid) -> np.ndarray:
    """Share of each tile's footprint that lies on the slide, shape (ny, nx)."""
    xs, ys = _starts(grid)
    w0, h0 = grid.slide_size
    fx, fy = grid.footprint
    inside_x = np.where(xs + fx <= w0 + EPS, 1.0, (np.clip(xs + fx, 0, w0) - xs) / fx)
    inside_y = np.where(ys + fy <= h0 + EPS, 1.0, (np.clip(ys + fy, 0, h0) - ys) / fy)
    return inside_y[:, None] * inside_x[None, :]


def _mask_spans(starts: np.ndarray, size: float, scale: float, limit: int):
    """Mask-pixel index ranges covering [start, start + size): unclipped lo/hi, clipped lo/hi."""
    lo = np.floor(starts / scale + EPS).astype(np.int64)
    hi = np.ceil((starts + size) / scale - EPS).astype(np.int64)
    return lo, hi, np.clip(lo, 0, limit), np.clip(hi, 0, limit)


def tissue_fractions(grid: Grid, tissue: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    """Share of each tile's footprint on the tissue mask, shape (ny, nx).

    The mask pixel (a, b) covers level-0 [a*scale_x, (a+1)*scale_x) x [b*scale_y, ...). A tile is
    evaluated on the mask pixels that cover its footprint, and area outside the slide counts as
    not tissue.
    """
    mask_h, mask_w = tissue.shape
    xs, ys = _starts(grid)
    lx, hx, cx0, cx1 = _mask_spans(xs, grid.footprint[0], scale_x, mask_w)
    ly, hy, cy0, cy1 = _mask_spans(ys, grid.footprint[1], scale_y, mask_h)
    table = np.zeros((mask_h + 1, mask_w + 1), dtype=np.int32)  # summed-area table
    table[1:, 1:] = tissue.astype(np.int32).cumsum(0).cumsum(1)
    inside = (
        table[cy1[:, None], cx1[None, :]]
        - table[cy0[:, None], cx1[None, :]]
        - table[cy1[:, None], cx0[None, :]]
        + table[cy0[:, None], cx0[None, :]]
    )
    full_area = (hy - ly)[:, None] * (hx - lx)[None, :]
    return inside / full_area


def covered_mask(
    grid: Grid, kept: np.ndarray, shape: tuple[int, int], scale_x: float, scale_y: float
) -> np.ndarray:
    """Mask-grid pixels touched by at least one kept tile footprint."""
    h, w = shape
    xs, ys = _starts(grid)
    _, _, cx0, cx1 = _mask_spans(xs, grid.footprint[0], scale_x, w)
    _, _, cy0, cy1 = _mask_spans(ys, grid.footprint[1], scale_y, h)
    j, i = np.nonzero(kept)
    diff = np.zeros((h + 1, w + 1), dtype=np.int32)  # 2-D difference array
    np.add.at(diff, (cy0[j], cx0[i]), 1)
    np.add.at(diff, (cy0[j], cx1[i]), -1)
    np.add.at(diff, (cy1[j], cx0[i]), -1)
    np.add.at(diff, (cy1[j], cx1[i]), 1)
    return diff.cumsum(0).cumsum(1)[:h, :w] > 0


def scales_in_bounds(grid: Grid, scales: tuple[float, ...]) -> np.ndarray:
    """Boolean (ny, nx): the view at every scale lies entirely on the slide."""
    fov_x, fov_y = grid.fov(max(scales))
    w0, h0 = grid.slide_size
    cx = np.arange(grid.nx) * grid.step[0] + grid.footprint[0] / 2
    cy = np.arange(grid.ny) * grid.step[1] + grid.footprint[1] / 2
    fits_x = (cx - fov_x / 2 >= -EPS) & (cx + fov_x / 2 <= w0 + EPS)
    fits_y = (cy - fov_y / 2 >= -EPS) & (cy + fov_y / 2 <= h0 + EPS)
    return fits_y[:, None] & fits_x[None, :]


def select_tiles(
    grid: Grid,
    fractions: np.ndarray,
    min_tissue: float,
    boundary: str,
    scales: tuple[float, ...],
) -> np.ndarray:
    """Boolean (ny, nx): tiles with at least `min_tissue` tissue that satisfy the boundary policy.

    pad keeps tiles that hang off the slide (the missing area is padding and counts as not
    tissue). drop keeps only tiles whose views at every scale lie entirely on the slide.
    """
    if boundary not in BOUNDARY_POLICIES:
        raise ValueError(f"boundary must be one of {BOUNDARY_POLICIES}, got {boundary!r}")
    if not min_tissue > 0:
        raise ValueError("min_tissue must be positive, or empty tiles would be kept")
    kept = fractions >= min_tissue
    if boundary == "drop":
        kept &= scales_in_bounds(grid, scales)
    return kept


# --- tumor retention -------------------------------------------------------------------------


def tumor_retention(
    lesions: list, grid: Grid, kept: np.ndarray
) -> tuple[dict, dict[tuple[int, int], float]]:
    """How much tumor the kept tiles cover, in total and lesion by lesion.

    Pixel retention is the share of tumor area (level-0 px^2) inside the union of kept tile
    footprints, so overlapping tiles are not double counted. A lesion is missed when no kept tile
    covers any of it. High pixel retention can hide a missed small lesion, so both are reported.
    Also returns {(i, j): tumor share of the tile footprint} for kept tiles that touch tumor.
    """
    fx, fy = grid.footprint
    sx, sy = grid.step
    um2_per_px2 = grid.um_per_pixel[0] * grid.um_per_pixel[1]
    per_lesion = []
    tile_tumor: dict[tuple[int, int], float] = {}
    touched: set[tuple[int, int]] = set()
    kept_touched: set[tuple[int, int]] = set()
    total = retained_total = 0.0

    for index, lesion in enumerate(lesions):
        minx, miny, maxx, maxy = lesion.bounds
        i0, i1 = max(0, math.floor((minx - fx) / sx)), min(grid.nx - 1, math.floor(maxx / sx))
        j0, j1 = max(0, math.floor((miny - fy) / sy)), min(grid.ny - 1, math.floor(maxy / sy))
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1))
        ii, jj = ii.ravel(), jj.ravel()
        boxes = shapely.box(ii * sx, jj * sy, ii * sx + fx, jj * sy + fy)
        overlap = shapely.area(shapely.intersection(boxes, lesion))
        touching = overlap > 0
        is_kept = touching & kept[jj, ii]
        for i, j, area, k in zip(
            ii[touching], jj[touching], overlap[touching], is_kept[touching], strict=True
        ):
            key = (int(i), int(j))
            touched.add(key)
            if k:
                kept_touched.add(key)
                tile_tumor[key] = tile_tumor.get(key, 0.0) + float(area) / (fx * fy)
        if is_kept.any():
            covered = shapely.union_all(boxes[is_kept])
            retained = float(shapely.area(shapely.intersection(covered, lesion)))
        else:
            retained = 0.0
        area = float(lesion.area)
        total += area
        retained_total += retained
        per_lesion.append(
            {
                "index": index,
                "bounds_level0": [minx, miny, maxx, maxy],
                "area_level0_px2": area,
                "area_um2": area * um2_per_px2,
                "equivalent_diameter_um": 2 * math.sqrt(area * um2_per_px2 / math.pi),
                "retained_fraction": retained / area,
                "tiles_touching": int(touching.sum()),
                "tiles_kept": int(is_kept.sum()),
            }
        )

    summary = {
        "lesions_total": len(lesions),
        "lesions_missed": sum(1 for lz in per_lesion if lz["tiles_kept"] == 0),
        "tumor_area_level0_px2": total,
        "tumor_area_um2": total * um2_per_px2,
        "retained_area_level0_px2": retained_total,
        "pixel_retained_fraction": retained_total / total if total else None,
        "tumor_tiles": len(touched),
        "tumor_tiles_kept": len(kept_touched),
        "per_lesion": per_lesion,
    }
    return summary, tile_tumor


# --- physically aligned reads ----------------------------------------------------------------


def pick_level(
    level_sizes: list[tuple[int, int]], um_per_pixel: tuple[float, float], target_um: float
) -> int:
    """Coarsest stored level that is at least as fine as the target on both axes.

    Raises if the target is finer than the native resolution: detail is never synthesized.
    """
    slack = 1 + CALIBRATION_REL_TOLERANCE
    if any(target_um * slack < native for native in um_per_pixel):
        raise ValueError(
            f"{target_um} um/px is finer than the native resolution {um_per_pixel} um/px"
        )
    best = 0
    for level in range(len(level_sizes)):
        sx, sy = level_scale(level_sizes, level)
        if um_per_pixel[0] * sx <= target_um * slack and um_per_pixel[1] * sy <= target_um * slack:
            best = level
    return best


def read_view(
    slide,  # noqa: ANN001
    center: tuple[float, float],
    tile_size: int,
    scale_um: float,
    um_per_pixel: tuple[float, float],
    max_read_pixels: int = DEFAULT_MAX_READ_PIXELS,
) -> tuple[np.ndarray, np.ndarray, int]:
    """One view: (RGB uint8 [tile_size, tile_size, 3], valid bool [tile_size, tile_size], level).

    Output pixel centres are placed at exact physical positions around `center` (level-0 pixels)
    and sampled bilinearly from the coarsest stored level that is fine enough, so views at
    different scales line up. `valid` is False where the view lies outside the slide.
    """
    sizes = list(slide.level_dimensions)
    level = pick_level(sizes, um_per_pixel, scale_um)
    sx, sy = level_scale(sizes, level)
    fov_x = tile_size * scale_um / um_per_pixel[0]
    fov_y = tile_size * scale_um / um_per_pixel[1]
    along = (np.arange(tile_size) + 0.5) / tile_size
    xs = center[0] - fov_x / 2 + along * fov_x  # level-0 position of each output pixel centre
    ys = center[1] - fov_y / 2 + along * fov_y
    w0, h0 = sizes[0]
    valid_x, valid_y = (xs >= 0) & (xs < w0), (ys >= 0) & (ys < h0)
    valid = valid_y[:, None] & valid_x[None, :]
    image = np.full((tile_size, tile_size, 3), 255, dtype=np.uint8)
    if not valid.any():
        return image, valid, level

    src_x, src_y = xs / sx - 0.5, ys / sy - 0.5  # array index coordinates at the chosen level
    cols, rows = np.flatnonzero(valid_x), np.flatnonzero(valid_y)
    level_w, level_h = sizes[level]
    rx0 = max(0, math.floor(src_x[cols[0]]))
    ry0 = max(0, math.floor(src_y[rows[0]]))
    rx1 = min(level_w, math.floor(src_x[cols[-1]]) + 2)
    ry1 = min(level_h, math.floor(src_y[rows[-1]]) + 2)
    read_w, read_h = rx1 - rx0, ry1 - ry0
    if read_w * read_h > max_read_pixels:
        raise ValueError(
            f"read of {read_w}x{read_h} pixels exceeds max_read_pixels={max_read_pixels}"
        )
    rgba = slide.read_region((round(rx0 * sx), round(ry0 * sy)), level, (read_w, read_h))
    source = np.full((read_h, read_w, 3), 255, dtype=np.uint8)  # transparent pixels become white
    alpha = np.asarray(rgba.getchannel("A")) > 0
    source[alpha] = np.asarray(rgba.convert("RGB"))[alpha]

    map_x = np.ascontiguousarray(np.broadcast_to((src_x - rx0).astype(np.float32), image.shape[:2]))
    map_y = np.ascontiguousarray(
        np.broadcast_to((src_y - ry0).astype(np.float32)[:, None], image.shape[:2])
    )
    sampled = cv2.remap(source, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    image[valid] = sampled[valid]
    return image, valid, level


# --- command ---------------------------------------------------------------------------------

MANIFEST_COLUMNS = (
    "tile_id",
    "grid_i",
    "grid_j",
    "x0",
    "y0",
    "x1",
    "y1",
    "center_x",
    "center_y",
    "tissue_fraction",
    "in_bounds_fraction",
    "all_scales_in_bounds",
    "tumor_area_fraction",
)


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {value}")
    return value


def _scales(text: str) -> tuple[float, ...]:
    try:
        values = tuple(float(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a comma-separated list of numbers"
        ) from None
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise argparse.ArgumentTypeError("scales must be positive and finite")
    if any(b <= a for a, b in zip(values, values[1:], strict=False)):
        raise argparse.ArgumentTypeError("scales must be strictly increasing (finest first)")
    return values


def _fraction(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {value}")
    return value


def _read_count(text: str) -> int | None:
    """Number of tiles to read for the benchmark; None means all of them."""
    if text == "all":
        return None
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a number or 'all'") from None
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux reports KiB


def _benchmark_reads(slide, grid, kept, scales, um, count, max_read_pixels) -> dict:  # noqa: ANN001
    """Time multi-scale reads of an evenly spaced, deterministic subset of kept tiles."""
    js, is_ = np.nonzero(kept)
    total = len(js)
    if total == 0 or count == 0:
        return {"tiles_read": 0, "all_tiles": False, "scales": len(scales)}
    pick = (
        np.arange(total)
        if count is None or count >= total
        else np.unique(np.linspace(0, total - 1, count).round().astype(int))
    )
    start = time.perf_counter()
    for k in pick:
        center = grid.center(int(is_[k]), int(js[k]))
        for scale in scales:
            read_view(slide, center, grid.tile_size, scale, um, max_read_pixels)
    seconds = time.perf_counter() - start
    mean_ms = seconds / len(pick) * 1000
    return {
        "tiles_read": int(len(pick)),
        "all_tiles": bool(len(pick) == total),
        "scales": len(scales),
        "seconds_total": seconds,
        "ms_per_tile_mean": mean_ms,
        "estimated_seconds_all_tiles": mean_ms / 1000 * total,
        "peak_rss_mb_after_reads": _peak_rss_mb(),
    }


def _save_overlay(rgb, kept, grid, mask_plan, lesions, lesion_summary, path: Path) -> None:  # noqa: ANN001
    factor = min(1.0, OVERLAY_MAX_SIDE / max(rgb.shape[:2]))
    size = (round(rgb.shape[1] * factor), round(rgb.shape[0] * factor))
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    k = factor / mask_plan.scale_x, factor / mask_plan.scale_y  # level-0 px to overlay px
    for j, i in zip(*np.nonzero(kept), strict=True):
        w = grid.window(int(i), int(j))
        cv2.rectangle(
            small,
            (round(w.x0 * k[0]), round(w.y0 * k[1])),
            (round(w.x1 * k[0]) - 1, round(w.y1 * k[1]) - 1),
            (0, 160, 0),
            1,
        )
    for lesion, info in zip(lesions, lesion_summary["per_lesion"], strict=True):
        colour = (255, 0, 0) if info["tiles_kept"] else (255, 0, 255)  # magenta: missed
        pts = np.array([(x * k[0], y * k[1]) for x, y in lesion.exterior.coords], dtype=np.int32)
        cv2.polylines(small, [pts], True, colour, 1)
        cx, cy = lesion.centroid.x * k[0], lesion.centroid.y * k[1]
        cv2.circle(small, (round(cx), round(cy)), 14, colour, 2)
    Image.fromarray(small).save(path)


def process(args: argparse.Namespace) -> tuple[int, dict]:
    start = time.perf_counter()
    stages: dict[str, float] = {}
    annotations = load_asap_xml(args.annotation) if args.annotation else []
    try:
        slide = openslide.OpenSlide(str(args.slide))
    except (openslide.OpenSlideError, OSError) as e:
        raise InspectionError(f"{args.slide.name} is not a supported slide: {e}") from e

    with slide:
        w0, h0 = slide.dimensions
        sizes = list(slide.level_dimensions)
        try:
            calibration = resolve_calibration(dict(slide.properties), sizes)
        except CalibrationError as e:
            return EXIT_CALIBRATION, {"status": "calibration_unresolved", "reason": str(e)}
        um = (calibration["um_per_pixel_x"], calibration["um_per_pixel_y"])
        try:
            pick_level(sizes, um, args.scales[0])  # the finest scale must not beat native
        except ValueError as e:
            raise InspectionError(str(e)) from e

        t = time.perf_counter()
        try:
            image, plan = make_preview(slide, args.max_source_pixels)
        except PreviewUnsupportedError as e:
            return EXIT_PREVIEW_UNSUPPORTED, {"status": "preview_unsupported", "reason": str(e)}
        rgb = np.asarray(image)
        tissue = detect_tissue(rgb)
        stages["preview_and_tissue"] = time.perf_counter() - t
        peak_after_tissue = _peak_rss_mb()

        t = time.perf_counter()
        grid = make_grid((w0, h0), um, args.tile_size, args.stride, args.scales[0])
        fractions = tissue_fractions(grid, tissue, plan.scale_x, plan.scale_y)
        passed = fractions >= args.min_tissue
        kept = select_tiles(grid, fractions, args.min_tissue, args.boundary, args.scales)
        bounds = in_bounds_fractions(grid)
        all_in = scales_in_bounds(grid, args.scales)
        stages["grid_and_selection"] = time.perf_counter() - t

        t = time.perf_counter()
        lesions, retention, tile_tumor = [], None, {}
        if annotations:
            lesions = tumor_lesions(annotations)
            retention, tile_tumor = tumor_retention(lesions, grid, kept)
        stages["retention"] = time.perf_counter() - t

        n_kept = int(kept.sum())
        reads = _benchmark_reads(
            slide, grid, kept, args.scales, um, args.read_tiles, args.max_read_pixels
        )

    covered = covered_mask(grid, kept, tissue.shape, plan.scale_x, plan.scale_y)
    tissue_px = int(tissue.sum())
    cells = grid.nx * grid.ny
    report = {
        "schema_version": 1,
        "status": "ok" if n_kept else "no_tiles",
        "slide": {"file_name": args.slide.name, "width": w0, "height": h0},
        "annotation_file": args.annotation.name if args.annotation else None,
        "parameters": {
            "tile_size": args.tile_size,
            "stride": args.stride,
            "scales_um": list(args.scales),
            "min_tissue": args.min_tissue,
            "boundary": args.boundary,
            "max_source_pixels": args.max_source_pixels,
            "max_read_pixels": args.max_read_pixels,
            "tissue_mask": {
                "min_saturation": MIN_SATURATION,
                "close_pixels": CLOSE_PIXELS,
                "min_object_pixels": MIN_OBJECT_PIXELS,
                "region_min_pixels": REGION_MIN_PIXELS,
                "region_margin_pixels": REGION_MARGIN_PIXELS,
            },
        },
        "calibration": calibration,
        "coordinate_frame": "level 0, origin upper-left, X right, Y down; footprints are half-open",
        "grid": {
            "nx": grid.nx,
            "ny": grid.ny,
            "cells_total": cells,
            "primary_scale_um": args.scales[0],
            "footprint_level0": list(grid.footprint),
            "step_level0": list(grid.step),
        },
        "mask": {
            "level": plan.level,
            "width": plan.width,
            "height": plan.height,
            "transform": {"scale_x": plan.scale_x, "scale_y": plan.scale_y},
        },
        "tissue": {
            "pixels_on_mask_grid": tissue_px,
            "fraction_of_slide": tissue_px / tissue.size,
            "covered_by_kept_tiles_fraction": (
                float((covered & tissue).sum() / tissue_px) if tissue_px else None
            ),
        },
        "tiles": {
            "kept": n_kept,
            "kept_fraction_of_cells": n_kept / cells,
            "rejected_by_tissue": int((~passed).sum()),
            "rejected_by_boundary": int((passed & ~kept).sum()),
            "kept_with_padding": int((kept & (bounds < 1)).sum()),
            "kept_with_padded_scale": int((kept & ~all_in).sum()),
            "slide_area_covered_fraction": float(covered.mean()),
            "primary_pixels_per_tile": args.tile_size**2,
            "scales_per_tile": len(args.scales),
        },
        "benchmark": {"stage_seconds": stages, "peak_rss_mb_after_tissue": peak_after_tissue},
    }
    report["benchmark"]["reads"] = reads
    if retention is not None:
        report["tumor_retention"] = retention

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.slide.stem
    with (args.out_dir / f"{stem}.tiles.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(MANIFEST_COLUMNS)
        for j, i in zip(*np.nonzero(kept), strict=True):
            i, j = int(i), int(j)
            w = grid.window(i, j)
            cx, cy = grid.center(i, j)
            tumor = tile_tumor.get((i, j))
            writer.writerow(
                [
                    f"{i}_{j}",
                    i,
                    j,
                    w.x0,
                    w.y0,
                    w.x1,
                    w.y1,
                    cx,
                    cy,
                    float(fractions[j, i]),
                    float(bounds[j, i]),
                    bool(all_in[j, i]),
                    "" if not annotations else float(tumor or 0.0),
                ]
            )
    report["manifest"] = f"{stem}.tiles.csv"
    _save_overlay(
        rgb,
        kept,
        grid,
        plan,
        lesions,
        retention or {"per_lesion": []},
        args.out_dir / f"{stem}.tiles_overlay.png",
    )
    report["run"] = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "elapsed_seconds": time.perf_counter() - start,
        "peak_rss_mb": _peak_rss_mb(),
        "software": {
            "python": platform.python_version(),
            "openslide_python": openslide.__version__,
            "openslide_library": openslide.__library_version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "shapely": shapely.__version__,
        },
    }
    (args.out_dir / f"{stem}.tiles.json").write_text(json.dumps(report, indent=2) + "\n")
    return (0 if n_kept else EXIT_NO_TILES), report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tile a slide: grid, tissue filter, retention.")
    parser.add_argument("slide", type=Path)
    parser.add_argument("--annotation", type=Path, default=None, help="ASAP XML, for retention")
    parser.add_argument("--out-dir", type=Path, default=Path("data/tiles"))
    parser.add_argument("--tile-size", type=_positive_int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--stride", type=_positive_int, default=None, help="default: tile size")
    parser.add_argument(
        "--scales",
        type=_scales,
        default=_scales(DEFAULT_SCALES),
        help="um/px of each view, finest first; the first defines the grid (default 0.5,2,8)",
    )
    parser.add_argument("--min-tissue", type=_fraction, default=DEFAULT_MIN_TISSUE)
    parser.add_argument("--boundary", choices=BOUNDARY_POLICIES, default="pad")
    parser.add_argument(
        "--read-tiles",
        type=_read_count,
        default=_read_count(DEFAULT_READ_TILES),
        help="tiles to read for the benchmark: a number, 0, or 'all'",
    )
    parser.add_argument("--max-source-pixels", type=int, default=DEFAULT_MAX_SOURCE_PIXELS)
    parser.add_argument("--max-read-pixels", type=int, default=DEFAULT_MAX_READ_PIXELS)
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:  # argparse exits on bad input; report the code instead
        return int(e.code or 0)
    args.stride = args.stride or args.tile_size
    if not args.slide.is_file():
        print(f"error: {args.slide} does not exist or is not a file", file=sys.stderr)
        return EXIT_BAD_INPUT
    try:
        code, report = process(args)
    except (AnnotationError, InspectionError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if code in (EXIT_CALIBRATION, EXIT_PREVIEW_UNSUPPORTED):
        print(f"error: {report['status'].replace('_', ' ')}: {report['reason']}", file=sys.stderr)
        return code
    summary = {k: report[k] for k in ("tissue", "tiles", "tumor_retention") if k in report}
    summary["tumor_retention"] = {
        k: v for k, v in summary.get("tumor_retention", {}).items() if k != "per_lesion"
    } or None
    print(json.dumps({k: v for k, v in summary.items() if v is not None}, indent=2))
    if code == EXIT_NO_TILES:
        print("error: no tiles passed the tissue filter", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
