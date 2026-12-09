"""Shared fixtures: small synthetic pyramidal TIFFs that OpenSlide reads."""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

SlideFactory = Callable[..., Path]


@pytest.fixture
def make_slide(tmp_path: Path) -> SlideFactory:
    """Return a factory writing a tiled, uncompressed pyramidal TIFF.

    ``mpp_x``/``mpp_y`` (microns per pixel) are written as TIFF resolution tags, which OpenSlide
    turns into ``openslide.mpp-*``. ``None`` omits calibration for that axis pair. ``pixels`` is
    an optional (height, width, 3) uint8 level-0 image replacing the default noise; lower levels
    are resized from it.
    """

    def factory(
        name: str = "slide.tif",
        level_sizes: Sequence[tuple[int, int]] = ((1500, 1000), (750, 500), (375, 250)),
        mpp_x: float | None = 0.5,
        mpp_y: float | None = 0.5,
        pixels: np.ndarray | None = None,
    ) -> Path:
        rng = np.random.default_rng(0)
        w0, h0 = level_sizes[0]
        if pixels is None:
            pixels = rng.integers(0, 255, (h0, w0, 3), dtype=np.uint8)
        base = Image.fromarray(pixels)
        path = tmp_path / name
        resolution = None
        if mpp_x is not None and mpp_y is not None:
            resolution = (10_000 / mpp_x, 10_000 / mpp_y)  # pixels per centimetre
        with tifffile.TiffWriter(path) as tw:
            for i, (w, h) in enumerate(level_sizes):
                tw.write(
                    np.asarray(base.resize((w, h))),
                    tile=(256, 256),
                    photometric="rgb",
                    resolution=resolution,
                    resolutionunit="CENTIMETER" if resolution else None,
                    subfiletype=0 if i == 0 else 1,
                )
        return path

    return factory
