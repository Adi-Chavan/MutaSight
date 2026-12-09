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

import math
from dataclasses import dataclass

import cv2
import numpy as np
import shapely

from wsi import (
    CALIBRATION_REL_TOLERANCE,
    EPS,
    Window,
    level_scale,
)

DEFAULT_MAX_READ_PIXELS = 16_000_000
BOUNDARY_POLICIES = ("pad", "drop")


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
    inside_x = (np.clip(xs + fx, 0, w0) - np.clip(xs, 0, w0)) / fx
    inside_y = (np.clip(ys + fy, 0, h0) - np.clip(ys, 0, h0)) / fy
    return inside_y[:, None] * inside_x[None, :]


def tissue_fractions(grid: Grid, tissue: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    """Share of each tile's footprint on the tissue mask, shape (ny, nx).

    The mask pixel (a, b) covers level-0 [a*scale_x, (a+1)*scale_x) x [b*scale_y, ...). A tile is
    evaluated on the mask pixels that cover its footprint, and area outside the slide counts as
    not tissue.
    """
    mask_h, mask_w = tissue.shape
    xs, ys = _starts(grid)

    def spans(starts: np.ndarray, size: float, scale: float, limit: int):
        lo = np.floor(starts / scale + EPS).astype(np.int64)
        hi = np.ceil((starts + size) / scale - EPS).astype(np.int64)
        return lo, hi, np.clip(lo, 0, limit), np.clip(hi, 0, limit)

    lx, hx, cx0, cx1 = spans(xs, grid.footprint[0], scale_x, mask_w)
    ly, hy, cy0, cy1 = spans(ys, grid.footprint[1], scale_y, mask_h)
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
        fov_x, fov_y = grid.fov(max(scales))
        w0, h0 = grid.slide_size
        cx = np.arange(grid.nx) * grid.step[0] + grid.footprint[0] / 2
        cy = np.arange(grid.ny) * grid.step[1] + grid.footprint[1] / 2
        fits_x = (cx - fov_x / 2 >= -EPS) & (cx + fov_x / 2 <= w0 + EPS)
        fits_y = (cy - fov_y / 2 >= -EPS) & (cy + fov_y / 2 <= h0 + EPS)
        kept &= fits_y[:, None] & fits_x[None, :]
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
