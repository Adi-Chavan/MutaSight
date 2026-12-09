"""Shared slide helpers: calibration, bounded previews with a level-0 transform, checksum.

Level-0 frame: upper-left origin, X right, Y down. A preview pixel (i, j) covers the half-open
level-0 rectangle [i*scale_x, (i+1)*scale_x) x [j*scale_y, (j+1)*scale_y).
"""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

# A read holds RGBA (4 B/px) plus an RGB copy (3 B/px) before PNG encoding, so peak memory is
# roughly 8 B per source pixel. 25M pixels keeps that near 200 MB.
DEFAULT_MAX_SOURCE_PIXELS = 25_000_000
CALIBRATION_REL_TOLERANCE = 1e-4  # candidate spacings within 0.01% count as agreeing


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


# --- geometry --------------------------------------------------------------------------------
#
# Everything is anchored in level-0 pixel coordinates (floats). A pixel (i, j) of a level with
# downsample (sx, sy) covers the half-open level-0 rectangle [i*sx, (i+1)*sx) x [j*sy, (j+1)*sy)
# and its centre is ((i + 0.5)*sx, (j + 0.5)*sy). Integers appear only when reading pixels.

_EPS = 1e-9  # absorbs float noise so a footprint computed from integers reads back the same


@dataclass(frozen=True)
class Window:
    """Half-open level-0 rectangle [x0, x1) x [y0, y1): the footprint a caller asks for."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in (self.x0, self.y0, self.x1, self.y1)):
            raise ValueError("window coordinates must be finite")
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError(f"window must have positive size, got {self}")

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


# (x, y, width, height) in pixels of one stored level
ReadWindow = tuple[int, int, int, int]


def level_scale(level_sizes: list[tuple[int, int]], level: int) -> tuple[float, float]:
    """Level-0 pixels per level pixel on each axis. May be noninteger and differ per axis."""
    w0, h0 = level_sizes[0]
    w, h = level_sizes[level]
    return w0 / w, h0 / h


def plan_read(
    window: Window, scale_x: float, scale_y: float, level_size: tuple[int, int]
) -> ReadWindow:
    """Smallest whole-pixel window of a level that covers `window`, clipped to the level."""
    w, h = level_size
    x0 = max(0, math.floor(window.x0 / scale_x + _EPS))
    y0 = max(0, math.floor(window.y0 / scale_y + _EPS))
    x1 = min(w, math.ceil(window.x1 / scale_x - _EPS))
    y1 = min(h, math.ceil(window.y1 / scale_y - _EPS))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"{window} is outside the level ({w}x{h} pixels)")
    return x0, y0, x1 - x0, y1 - y0


def read_footprint(read_window: ReadWindow, scale_x: float, scale_y: float) -> Window:
    """The actual level-0 footprint of an integer-aligned read window."""
    x, y, w, h = read_window
    return Window(x * scale_x, y * scale_y, (x + w) * scale_x, (y + h) * scale_y)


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
