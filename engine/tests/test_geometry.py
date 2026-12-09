import pytest

from wsi import Window, level_scale, plan_read, read_footprint


def test_level_scale_is_per_axis_and_may_be_noninteger() -> None:
    sizes = [(1000, 500), (333, 250)]
    assert level_scale(sizes, 0) == (1.0, 1.0)
    sx, sy = level_scale(sizes, 1)
    assert sx == pytest.approx(1000 / 333)
    assert sy == pytest.approx(2.0)


def test_window_is_half_open_and_must_be_nonempty() -> None:
    w = Window(10, 20, 30, 60)
    assert (w.width, w.height) == (20, 40)
    for bad in [(5, 0, 5, 10), (0, 5, 10, 5), (9, 0, 1, 10)]:
        with pytest.raises(ValueError):
            Window(*bad)


def test_aligned_window_reads_exactly_that_window() -> None:
    win = Window(64, 64, 128, 128)
    rw = plan_read(win, 32.0, 32.0, (1000, 1000))
    assert rw == (2, 2, 2, 2)  # (level_x, level_y, width, height) in level pixels
    assert read_footprint(rw, 32.0, 32.0) == win


def test_unaligned_window_is_covered_by_whole_pixels() -> None:
    win = Window(100.5, 50.2, 300.1, 200.9)
    rw = plan_read(win, 4.0, 4.0, (1000, 1000))
    assert rw == (25, 12, 51, 39)  # floor(25.125), floor(12.55), ceil(75.025)-25, ceil(50.225)-12
    fp = read_footprint(rw, 4.0, 4.0)
    assert (fp.x0, fp.y0, fp.x1, fp.y1) == (100.0, 48.0, 304.0, 204.0)
    assert fp.x0 <= win.x0 and fp.y0 <= win.y0 and fp.x1 >= win.x1 and fp.y1 >= win.y1


def test_axes_are_independent() -> None:
    win = Window(0, 0, 40, 80)
    assert plan_read(win, 2.0, 4.0, (100, 100)) == (0, 0, 20, 20)  # width from X, height from Y
    assert plan_read(Window(0, 0, 80, 40), 2.0, 4.0, (100, 100)) == (0, 0, 40, 10)


def test_noninteger_downsample_round_trips() -> None:
    sx, sy = 1500 / 751, 1000 / 333
    rw = (17, 5, 40, 23)
    assert plan_read(read_footprint(rw, sx, sy), sx, sy, (751, 333)) == rw


def test_window_is_clipped_to_the_level_and_must_overlap_it() -> None:
    assert plan_read(Window(-50, -50, 100, 100), 10.0, 10.0, (8, 8)) == (0, 0, 8, 8)
    with pytest.raises(ValueError, match="outside"):
        plan_read(Window(1000, 1000, 1100, 1100), 10.0, 10.0, (8, 8))
