import pytest
from PIL import Image

from mutasight.errors import PreviewUnsupportedError
from mutasight.preview import make_preview, plan_preview

LEVELS = [(1500, 1000), (750, 500), (375, 250)]


def test_picks_finest_level_within_cap() -> None:
    assert plan_preview(LEVELS, max_source_pixels=400_000).level == 1
    assert plan_preview(LEVELS, max_source_pixels=10**9).level == 0


def test_explicit_level_over_cap_is_unsupported() -> None:
    with pytest.raises(PreviewUnsupportedError, match="level 0"):
        plan_preview(LEVELS, max_source_pixels=100_000, level=0)


def test_no_level_fits_is_unsupported() -> None:
    with pytest.raises(PreviewUnsupportedError, match="smallest"):
        plan_preview(LEVELS, max_source_pixels=1_000)


def test_invalid_requests_are_unsupported() -> None:
    with pytest.raises(PreviewUnsupportedError):
        plan_preview(LEVELS, max_source_pixels=10**9, level=7)
    with pytest.raises(PreviewUnsupportedError):
        plan_preview(LEVELS, max_source_pixels=0)


def test_transform_maps_preview_to_level0_and_back() -> None:
    plan = plan_preview(LEVELS, max_source_pixels=400_000)  # level 1, 750x500
    assert plan.to_level0(0, 0) == (0.0, 0.0)
    assert plan.to_level0(750, 500) == (1500.0, 1000.0)  # far corner (half-open boundary)
    x, y = plan.to_level0(123.5, 77.25)
    assert plan.from_level0(x, y) == pytest.approx((123.5, 77.25))


def test_transform_handles_noninteger_downsample_per_axis() -> None:
    plan = plan_preview([(1500, 1000), (751, 333)], max_source_pixels=10**6, level=1)
    assert plan.scale_x == pytest.approx(1500 / 751)
    assert plan.scale_y == pytest.approx(1000 / 333)
    assert plan.to_level0(751, 333) == pytest.approx((1500.0, 1000.0))


class FakeSlide:
    """Records read_region calls so tests can prove nothing was decoded."""

    level_dimensions = tuple(LEVELS)

    def __init__(self) -> None:
        self.reads: list[tuple] = []

    def read_region(
        self, location: tuple[int, int], level: int, size: tuple[int, int]
    ) -> Image.Image:
        self.reads.append((location, level, size))
        return Image.new("RGBA", size, (10, 20, 30, 255))


def test_cap_is_enforced_before_any_read() -> None:
    slide = FakeSlide()
    with pytest.raises(PreviewUnsupportedError):
        make_preview(slide, max_source_pixels=1_000)
    assert slide.reads == []


def test_make_preview_reads_whole_level_once_and_returns_rgb() -> None:
    slide = FakeSlide()
    image, plan = make_preview(slide, max_source_pixels=400_000)
    assert slide.reads == [((0, 0), 1, (750, 500))]
    assert image.mode == "RGB"
    assert image.size == (plan.width, plan.height) == (750, 500)
    assert image.getpixel((0, 0)) == (10, 20, 30)


def test_transparent_pixels_become_white_not_black() -> None:
    class Transparent(FakeSlide):
        def read_region(self, location, level, size):  # type: ignore[no-untyped-def]
            return Image.new("RGBA", size, (0, 0, 0, 0))

    image, _ = make_preview(Transparent(), max_source_pixels=400_000)
    assert image.getpixel((5, 5)) == (255, 255, 255)
