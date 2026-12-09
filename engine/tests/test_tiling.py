"""Tile grid, tissue filtering, tumor retention and physically aligned multi-scale reads."""

import numpy as np
import openslide
import pytest
from shapely.geometry import Polygon

from tiling import (
    covered_mask,
    in_bounds_fractions,
    make_grid,
    pick_level,
    read_view,
    select_tiles,
    tissue_fractions,
    tumor_retention,
)

# A 1000 x 800 slide at 1 um per pixel, so a tile of N pixels at 1 um/px spans N level-0 pixels.
SLIDE = (1000, 800)
UM = (1.0, 1.0)


def grid(slide=SLIDE, um=UM, tile=100, stride=100, scale=1.0):
    return make_grid(slide, um, tile, stride, scale)


# --- grid ------------------------------------------------------------------------------------


def test_grid_covers_the_slide_with_exact_coordinates() -> None:
    g = grid()
    assert (g.nx, g.ny) == (10, 8)
    w = g.window(3, 2)
    assert (w.x0, w.y0, w.x1, w.y1) == (300, 200, 400, 300)
    assert g.center(3, 2) == (350, 250)


def test_grid_includes_the_partial_tile_at_the_edge() -> None:
    g = grid(slide=(1050, 800))
    assert g.nx == 11
    assert g.window(10, 0).x1 == 1100  # extends past the slide: the boundary policy handles it


def test_footprint_is_physical_and_per_axis() -> None:
    g = grid(um=(0.5, 0.25), tile=64, stride=64, scale=1.0)
    assert g.footprint == (128.0, 256.0)  # 64 px * 1 um / 0.5 um and / 0.25 um
    assert g.step == (128.0, 256.0)


def test_stride_controls_overlap_and_gaps() -> None:
    overlap = grid(tile=100, stride=50)
    assert overlap.window(1, 0).x0 == 50 and overlap.window(0, 0).x1 == 100
    gap = grid(tile=100, stride=200)
    assert gap.window(1, 0).x0 == 200 and gap.window(0, 0).x1 == 100


def test_coordinates_do_not_drift_and_repeat() -> None:
    a = grid(slide=(97792, 219648), um=(0.243094, 0.243094), tile=256, stride=256, scale=0.5)
    b = grid(slide=(97792, 219648), um=(0.243094, 0.243094), tile=256, stride=256, scale=0.5)
    i = a.nx - 1
    assert a.window(i, 0) == b.window(i, 0)
    assert a.window(i, 0).x0 == i * a.step[0]  # multiplied from the index, never accumulated


@pytest.mark.parametrize(("tile", "stride"), [(0, 10), (-1, 10), (10, 0), (10, -5)])
def test_invalid_tile_size_or_stride_is_rejected(tile: int, stride: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        grid(tile=tile, stride=stride)


def test_invalid_scale_or_calibration_is_rejected() -> None:
    with pytest.raises(ValueError):
        grid(scale=0)
    with pytest.raises(ValueError):
        grid(um=(0.0, 1.0))


def test_interior_tiles_are_exactly_in_bounds_despite_noninteger_footprints() -> None:
    g = grid(slide=(97792, 219648), um=(0.243094, 0.243094), tile=256, stride=256, scale=0.5)
    f = in_bounds_fractions(g)
    assert (f[:-1, :-1] == 1.0).all()  # only the last row and column hang off the slide
    assert 0 < f[-1, -1] < 1 and 0 < f[0, -1] < 1


# --- tissue filtering ------------------------------------------------------------------------


def mask_with_block(shape=(80, 100), rows=(20, 40), cols=(30, 60)) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[rows[0] : rows[1], cols[0] : cols[1]] = True
    return mask


def test_tissue_fraction_is_exact_when_tiles_align_with_the_mask() -> None:
    g = grid()
    f = tissue_fractions(g, mask_with_block(), 10.0, 10.0)  # mask pixel = 10 level-0 px
    assert f.shape == (8, 10)
    assert f[2:4, 3:6].tolist() == [[1.0] * 3] * 2
    assert f.sum() == 6.0


def test_partial_overlap_gives_a_fraction() -> None:
    g = grid()
    mask = np.zeros((80, 100), dtype=bool)
    mask[0:5, 0:10] = True  # the top half of tile (0, 0)
    assert tissue_fractions(g, mask, 10.0, 10.0)[0, 0] == pytest.approx(0.5)


def test_edge_tile_counts_missing_area_as_not_tissue() -> None:
    g = grid(slide=(1050, 800))
    mask = np.ones((80, 105), dtype=bool)  # tissue everywhere on the slide
    f = tissue_fractions(g, mask, 10.0, 10.0)
    assert f[0, 9] == 1.0
    assert f[0, 10] == pytest.approx(0.5)  # half of this tile hangs off the slide


def test_covered_mask_marks_exactly_the_kept_footprints() -> None:
    g = grid()
    kept = np.zeros((g.ny, g.nx), dtype=bool)
    kept[2:4, 3:6] = True
    covered = covered_mask(g, kept, (80, 100), 10.0, 10.0)
    assert (covered == mask_with_block()).all()


def test_covered_mask_does_not_double_count_overlapping_tiles() -> None:
    g = grid(tile=100, stride=50)
    covered = covered_mask(g, np.ones((g.ny, g.nx), dtype=bool), (80, 100), 10.0, 10.0)
    assert covered.all()


def select(g, fractions, min_tissue=0.5, boundary="pad", scales=(1.0,)):
    return select_tiles(g, fractions, min_tissue, boundary, scales)


def test_selection_keeps_tiles_at_or_above_the_threshold_and_is_deterministic() -> None:
    g = grid()
    f = tissue_fractions(g, mask_with_block(), 10.0, 10.0)
    kept = select(g, f)
    assert kept.sum() == 6
    assert (kept == select(g, f)).all()
    assert select(g, f, min_tissue=1.0).sum() == 6  # a fraction equal to the threshold is kept
    assert select(g, f, min_tissue=1.0000001).sum() == 0


def test_no_tissue_keeps_no_tiles() -> None:
    g = grid()
    f = tissue_fractions(g, np.zeros((80, 100), dtype=bool), 10.0, 10.0)
    assert not select(g, f, min_tissue=0.0001).any()


def test_pad_keeps_edge_tiles_and_drop_removes_them() -> None:
    g = grid(slide=(1050, 800))
    f = tissue_fractions(g, np.ones((80, 105), dtype=bool), 10.0, 10.0)
    assert select(g, f, min_tissue=0.5, boundary="pad")[0, 10]
    dropped = select(g, f, min_tissue=0.5, boundary="drop")
    assert not dropped[:, 10].any()
    assert dropped[:, :10].all()


def test_drop_considers_the_largest_scale_footprint() -> None:
    g = grid()  # slide 1000 x 800, tiles of 100 px
    f = np.ones((g.ny, g.nx))
    kept = select(g, f, boundary="drop", scales=(1.0, 3.0))  # the 3 um view spans 300 px
    # tile centres are 100 * index + 50, and a 300 px view fits when its centre is within
    # [150, 850] on x and [150, 650] on y, which is indices 1..8 and 1..6
    assert not kept[:, 0].any() and not kept[0, :].any()
    assert kept[1:7, 1:9].all()
    assert kept.sum() == 6 * 8


def test_unknown_boundary_policy_is_rejected() -> None:
    g = grid()
    with pytest.raises(ValueError, match="boundary"):
        select(g, np.ones((g.ny, g.nx)), boundary="mirror")


# --- tumor retention -------------------------------------------------------------------------


def square(x0, y0, x1, y1) -> Polygon:
    return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def test_small_lesion_can_be_missed_while_pixel_retention_stays_high() -> None:
    g = grid()
    kept = np.zeros((g.ny, g.nx), dtype=bool)
    kept[0:3, 0:3] = True  # tiles over the large lesion
    large, small = square(0, 0, 300, 300), square(555, 555, 565, 565)
    summary, _ = tumor_retention([large, small], g, kept)
    assert summary["pixel_retained_fraction"] > 0.998  # 90000 of 90100 px^2
    assert summary["lesions_total"] == 2
    assert summary["lesions_missed"] == 1
    assert summary["per_lesion"][1]["retained_fraction"] == 0.0
    assert summary["per_lesion"][1]["tiles_kept"] == 0
    assert summary["per_lesion"][1]["tiles_touching"] == 1
    assert summary["per_lesion"][0]["retained_fraction"] == 1.0


def test_lesion_spanning_kept_and_dropped_tiles_is_partly_retained() -> None:
    g = grid()
    kept = np.zeros((g.ny, g.nx), dtype=bool)
    kept[0, 0] = True
    summary, fractions = tumor_retention([square(50, 0, 150, 100)], g, kept)
    assert summary["per_lesion"][0]["retained_fraction"] == pytest.approx(0.5)
    assert summary["lesions_missed"] == 0
    assert summary["tumor_tiles"] == 2 and summary["tumor_tiles_kept"] == 1
    assert fractions == {(0, 0): pytest.approx(0.5)}  # tumor share of the kept tile


def test_overlapping_tiles_do_not_double_count_area() -> None:
    g = grid(tile=100, stride=50)
    kept = np.ones((g.ny, g.nx), dtype=bool)
    summary, _ = tumor_retention([square(120, 120, 180, 180)], g, kept)
    assert summary["pixel_retained_fraction"] == pytest.approx(1.0)


def test_lesion_size_is_reported_in_physical_units() -> None:
    g = grid(um=(0.5, 0.5))
    kept = np.ones((g.ny, g.nx), dtype=bool)
    summary, _ = tumor_retention([square(0, 0, 100, 100)], g, kept)
    lesion = summary["per_lesion"][0]
    assert lesion["area_um2"] == pytest.approx(2500)  # 100 x 100 px at 0.5 um
    assert lesion["equivalent_diameter_um"] == pytest.approx(2 * np.sqrt(2500 / np.pi))


def test_no_lesions_gives_an_explicit_empty_summary() -> None:
    g = grid()
    summary, fractions = tumor_retention([], g, np.ones((g.ny, g.nx), dtype=bool))
    assert summary["lesions_total"] == 0
    assert summary["pixel_retained_fraction"] is None
    assert fractions == {}


# --- physically aligned reads ----------------------------------------------------------------

LEVELS = ((1500, 1000), (750, 500), (375, 250))
MPP0 = (0.5, 0.5)


@pytest.fixture
def open_slide(make_slide):
    handles = []

    def factory(**kwargs):
        slide = openslide.OpenSlide(str(make_slide(**kwargs)))
        handles.append(slide)
        return slide

    yield factory
    for h in handles:
        h.close()


@pytest.mark.parametrize(
    ("target", "level"), [(0.5, 0), (0.99, 0), (1.0, 1), (1.5, 1), (2.0, 2), (3.0, 2), (50.0, 2)]
)
def test_the_coarsest_level_that_is_fine_enough_is_chosen(target: float, level: int) -> None:
    assert pick_level(list(LEVELS), MPP0, target) == level


def test_level_must_be_fine_enough_on_both_axes() -> None:
    # x is 0.5 and y is 0.25 um at level 0: a 1 um target needs level 1 (1.0, 0.5), not level 2
    assert pick_level(list(LEVELS), (0.5, 0.25), 1.0) == 1


def test_a_target_finer_than_native_resolution_is_rejected() -> None:
    with pytest.raises(ValueError, match="finer than"):
        pick_level(list(LEVELS), MPP0, 0.25)


def test_views_at_every_scale_share_the_same_center(open_slide) -> None:
    pixels = np.zeros((1000, 1500, 3), dtype=np.uint8)
    pixels[490:510, 690:710] = 255  # a 20 px bright block centered on level-0 (700, 500)
    slide = open_slide(pixels=pixels)
    for scale in (0.5, 1.0, 2.0):
        image, valid, _ = read_view(slide, (700.0, 500.0), 64, scale, MPP0)
        weight = image[:, :, 0].astype(float)
        ys, xs = np.mgrid[0:64, 0:64] + 0.5
        cx, cy = (weight * xs).sum() / weight.sum(), (weight * ys).sum() / weight.sum()
        assert (cx, cy) == pytest.approx((32.0, 32.0), abs=0.5), scale
        assert valid.all()


def test_view_pixels_sample_the_physical_position_they_claim(open_slide) -> None:
    # R encodes level-0 x (1 gray per pixel, wrapping at 256), G encodes y, B is zero
    yy, xx = np.mgrid[0:1000, 0:1500]
    pixels = np.stack([xx % 256, yy % 256, np.zeros_like(xx)], axis=-1).astype(np.uint8)
    slide = open_slide(pixels=pixels)
    for scale in (0.5, 1.0, 2.0):
        image, _, _ = read_view(slide, (640.0, 384.0), 32, scale, MPP0)
        fov = 32 * scale / 0.5  # level-0 pixels spanned
        u = np.arange(32)
        x = 640 - fov / 2 + (u + 0.5) * fov / 32  # level-0 position of each output pixel centre
        y = 384 - fov / 2 + (u + 0.5) * fov / 32
        assert np.abs(image[0, :, 0] - (x - 0.5) % 256).max() < 1.5, (
            scale
        )  # pixel n has value n % 256
        assert np.abs(image[:, 0, 1] - (y - 0.5) % 256).max() < 1.5, scale


def test_tile_hanging_off_the_slide_is_padded_white_with_an_exact_validity_mask(open_slide) -> None:
    slide = open_slide()  # noise content
    image, valid, _ = read_view(slide, (10.0, 10.0), 32, 1.0, MPP0)  # spans x, y from -22 to 42
    assert valid.sum() == 21 * 21  # output pixel centres at X >= 0 start at column 11
    assert valid[11:, 11:].all() and not valid[:11].any() and not valid[:, :11].any()
    assert (image[~valid] == 255).all()
    assert (image[valid] < 255).any()


def test_tile_entirely_outside_the_slide_is_all_padding(open_slide) -> None:
    slide = open_slide()
    image, valid, _ = read_view(slide, (-500.0, -500.0), 16, 1.0, MPP0)
    assert not valid.any() and (image == 255).all()


def test_view_at_the_far_edge_is_padded_on_the_far_side(open_slide) -> None:
    slide = open_slide()
    image, valid, _ = read_view(slide, (1495.0, 995.0), 32, 1.0, MPP0)
    assert valid.sum() == 18 * 18  # centres at X = 1464, 1466, ... 1498 are on the slide
    assert valid[:18, :18].all() and (image[~valid] == 255).all()


def test_view_outputs_are_uint8_rgb_of_the_requested_size(open_slide) -> None:
    slide = open_slide()
    image, valid, level = read_view(slide, (700.0, 500.0), 48, 2.0, MPP0)
    assert image.shape == (48, 48, 3) and image.dtype == np.uint8
    assert valid.shape == (48, 48) and valid.dtype == bool
    assert level == 2


def test_oversized_reads_are_refused_before_decoding(open_slide) -> None:
    slide = open_slide()
    with pytest.raises(ValueError, match="max_read_pixels"):
        read_view(slide, (700.0, 500.0), 64, 2.0, MPP0, max_read_pixels=100)


def test_anisotropic_spacing_gives_a_per_axis_field_of_view(open_slide) -> None:
    pixels = np.zeros((1000, 1500, 3), dtype=np.uint8)
    pixels[480:520, 680:720] = 255  # 40 x 40 px block: 20 x 10 um at 0.5 x 0.25 um/px
    slide = open_slide(pixels=pixels, mpp_x=0.5, mpp_y=0.25)
    image, _, _ = read_view(slide, (700.0, 500.0), 64, 1.0, (0.5, 0.25))
    bright = image[:, :, 0] > 127
    height, width = bright.any(axis=1).sum(), bright.any(axis=0).sum()
    assert width == pytest.approx(20, abs=1.5)  # 20 um at 1 um/px
    assert height == pytest.approx(10, abs=1.5)  # 10 um at 1 um/px
