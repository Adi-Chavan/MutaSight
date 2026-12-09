"""Bounded whole-slide previews with an explicit transform back to level 0.

Level-0 frame: upper-left origin, X right, Y down. A preview pixel (i, j) covers the half-open
level-0 rectangle [i*scale_x, (i+1)*scale_x) x [j*scale_y, (j+1)*scale_y).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from mutasight.errors import PreviewUnsupportedError

# A read holds RGBA (4 B/px) plus an RGB copy (3 B/px) before PNG encoding, so peak memory is
# roughly 8 B per source pixel. 25M pixels keeps that near 200 MB.
DEFAULT_MAX_SOURCE_PIXELS = 25_000_000


@dataclass(frozen=True)
class PreviewPlan:
    level: int
    width: int
    height: int
    scale_x: float  # level-0 pixels per preview pixel
    scale_y: float

    @property
    def source_pixels(self) -> int:
        return self.width * self.height

    def to_level0(self, x: float, y: float) -> tuple[float, float]:
        return x * self.scale_x, y * self.scale_y

    def from_level0(self, x: float, y: float) -> tuple[float, float]:
        return x / self.scale_x, y / self.scale_y


class _Slide(Protocol):
    @property
    def level_dimensions(self) -> Sequence[tuple[int, int]]: ...

    def read_region(
        self, location: tuple[int, int], level: int, size: tuple[int, int]
    ) -> Image.Image: ...


def plan_preview(
    level_sizes: Sequence[tuple[int, int]],
    max_source_pixels: int = DEFAULT_MAX_SOURCE_PIXELS,
    level: int | None = None,
) -> PreviewPlan:
    """Choose the stored level to read. Raises PreviewUnsupportedError before any pixel is read."""
    if max_source_pixels <= 0:
        raise PreviewUnsupportedError("max_source_pixels must be positive")
    if level is None:
        for i, (w, h) in enumerate(level_sizes):
            if w * h <= max_source_pixels:
                level = i
                break
        else:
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
    slide: _Slide,
    max_source_pixels: int = DEFAULT_MAX_SOURCE_PIXELS,
    level: int | None = None,
) -> tuple[Image.Image, PreviewPlan]:
    plan = plan_preview(slide.level_dimensions, max_source_pixels, level)
    rgba = slide.read_region((0, 0), plan.level, (plan.width, plan.height))
    rgb = Image.new("RGB", rgba.size, (255, 255, 255))  # unscanned (transparent) area is white
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    return rgb, plan
