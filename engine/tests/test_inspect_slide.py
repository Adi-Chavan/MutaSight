import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from inspect_slide import inspect_slide, main
from wsi import (
    InspectionError,
    PreviewUnsupportedError,
    calibration_from_properties,
    make_preview,
    plan_preview,
)

SCRIPT = Path(__file__).resolve().parents[1] / "inspect_slide.py"

# --- calibration ---

PHILIPS_CONFLICT = {
    "openslide.mpp-x": "0.24309399999999998",
    "openslide.mpp-y": "0.24309399999999998",
    "philips.DICOM_PIXEL_SPACING": '"0.000243094" "0.000243094"',
    "philips.PIIM_PIXEL_DATA_REPRESENTATION_SEQUENCE[0].DICOM_PIXEL_SPACING": (
        '"0.000243902" "0.000243902"'
    ),
}


def test_reported_when_only_openslide_mpp_present() -> None:
    cal = calibration_from_properties({"openslide.mpp-x": "0.5", "openslide.mpp-y": "0.25"})
    assert cal["x"]["status"] == "reported"
    assert cal["x"]["um_per_pixel"] == pytest.approx(0.5)
    assert cal["y"]["um_per_pixel"] == pytest.approx(0.25)  # axes are independent


def test_unavailable_when_no_spacing_at_all() -> None:
    cal = calibration_from_properties({})
    for axis in "xy":
        assert cal[axis]["status"] == "unavailable"
        assert cal[axis]["um_per_pixel"] is None
        assert cal[axis]["sources"] == []


@pytest.mark.parametrize("bad", ["0", "-0.5", "nan", "inf", "abc", ""])
def test_invalid_values_are_flagged_not_used(bad: str) -> None:
    cal = calibration_from_properties({"openslide.mpp-x": bad, "openslide.mpp-y": "0.5"})
    assert cal["x"]["status"] == "invalid"
    assert cal["x"]["um_per_pixel"] is None
    assert cal["y"]["status"] == "reported"  # a bad X does not poison Y


def test_conflicting_sources_give_no_value_and_list_every_candidate() -> None:
    cal = calibration_from_properties(PHILIPS_CONFLICT)
    for axis in "xy":
        assert cal[axis]["status"] == "conflicting"
        assert cal[axis]["um_per_pixel"] is None
        values = sorted(s["um_per_pixel"] for s in cal[axis]["sources"])
        assert values == pytest.approx([0.243094, 0.243094, 0.243902])


def test_agreeing_vendor_sources_are_reported() -> None:
    props = dict(PHILIPS_CONFLICT)
    props["philips.PIIM_PIXEL_DATA_REPRESENTATION_SEQUENCE[0].DICOM_PIXEL_SPACING"] = (
        '"0.000243094" "0.000243094"'
    )
    cal = calibration_from_properties(props)
    assert cal["x"]["status"] == "reported"
    assert cal["x"]["um_per_pixel"] == pytest.approx(0.243094)


def test_dicom_pixel_spacing_is_row_then_column() -> None:
    # DICOM lists (row spacing = Y, column spacing = X), in millimetres.
    props = {
        "openslide.mpp-x": "0.5",
        "openslide.mpp-y": "0.25",
        "philips.DICOM_PIXEL_SPACING": '"0.00025" "0.0005"',
    }
    cal = calibration_from_properties(props)
    assert cal["x"]["status"] == "reported"
    assert cal["y"]["status"] == "reported"


def test_swapped_dicom_axes_are_detected_as_conflict() -> None:
    props = {
        "openslide.mpp-x": "0.5",
        "openslide.mpp-y": "0.25",
        "philips.DICOM_PIXEL_SPACING": '"0.0005" "0.00025"',
    }
    cal = calibration_from_properties(props)
    assert cal["x"]["status"] == "conflicting"
    assert cal["y"]["status"] == "conflicting"


# --- preview ---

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


# --- inspection ---


def test_inspects_synthetic_slide(make_slide, tmp_path: Path) -> None:
    slide = make_slide(mpp_x=0.5, mpp_y=0.25)
    out = tmp_path / "out"
    result = inspect_slide(slide, out, max_source_pixels=400_000)

    report = json.loads(result.json_path.read_text())
    assert report["slide"]["file_name"] == "slide.tif"
    assert report["slide"]["size_bytes"] == slide.stat().st_size
    assert report["slide"]["sha256"] == hashlib.sha256(slide.read_bytes()).hexdigest()
    assert "/" not in report["slide"]["file_name"]  # relocatable: no absolute paths

    assert [(lv["width"], lv["height"]) for lv in report["levels"]] == [
        (1500, 1000),
        (750, 500),
        (375, 250),
    ]
    assert [lv["reported_downsample"] for lv in report["levels"]] == [1.0, 2.0, 4.0]
    assert report["calibration"]["x"]["um_per_pixel"] == pytest.approx(0.5)
    assert report["calibration"]["y"]["um_per_pixel"] == pytest.approx(0.25)
    resolved = report["calibration_resolution"]
    assert resolved["status"] == "resolved"
    assert resolved["um_per_pixel_x"] == pytest.approx(0.5)
    assert resolved["um_per_pixel_y"] == pytest.approx(0.25)

    preview = report["preview"]
    assert preview["status"] == "ok"
    assert preview["level"] == 1
    with Image.open(result.preview_path) as png:
        assert png.mode == "RGB"
        assert png.size == (preview["width"], preview["height"])
    t = preview["transform"]
    assert (preview["width"] * t["scale_x"], preview["height"] * t["scale_y"]) == (1500, 1000)
    assert report["run"]["elapsed_seconds"] >= 0


def test_missing_calibration_is_explicit_and_inspection_still_works(make_slide, tmp_path) -> None:
    slide = make_slide(mpp_x=None, mpp_y=None)
    result = inspect_slide(slide, tmp_path / "out", max_source_pixels=400_000)
    report = json.loads(result.json_path.read_text())
    assert report["calibration"]["x"]["status"] == "unavailable"
    assert report["calibration"]["x"]["um_per_pixel"] is None
    assert report["calibration_resolution"]["status"] == "unresolved"
    assert "no level-0 calibration" in report["calibration_resolution"]["reason"]
    assert report["preview"]["status"] == "ok"


def test_unsupported_preview_is_reported_in_json_without_png(make_slide, tmp_path) -> None:
    slide = make_slide()
    result = inspect_slide(slide, tmp_path / "out", max_source_pixels=1_000)
    report = json.loads(result.json_path.read_text())
    assert report["preview"]["status"] == "unsupported"
    assert "smallest" in report["preview"]["reason"]
    assert result.preview_path is None
    assert not list((tmp_path / "out").glob("*.png"))
    assert report["levels"]  # metadata is still delivered


def test_non_slide_file_is_rejected(tmp_path: Path) -> None:
    bogus = tmp_path / "notes.tif"
    bogus.write_text("not an image")
    with pytest.raises(InspectionError, match="notes.tif"):
        inspect_slide(bogus, tmp_path / "out")
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(InspectionError, match="does not exist"):
        inspect_slide(tmp_path / "nope.tif", tmp_path / "out")


# --- cli ---


def test_cli_success_writes_outputs(make_slide, tmp_path: Path, capsys) -> None:
    slide = make_slide()
    out = tmp_path / "out"
    code = main([str(slide), "--out-dir", str(out), "--max-source-pixels", "400000"])
    assert code == 0
    assert (out / "slide.inspection.json").is_file()
    assert (out / "slide.preview.png").is_file()
    assert "slide.inspection.json" in capsys.readouterr().out


def test_cli_unsupported_input_exits_2_with_message(tmp_path: Path, capsys) -> None:
    bogus = tmp_path / "bad.tif"
    bogus.write_text("nope")
    code = main([str(bogus), "--out-dir", str(tmp_path / "out")])
    assert code == 2
    assert "bad.tif" in capsys.readouterr().err


def test_cli_unsupported_preview_exits_3_but_writes_json(
    make_slide, tmp_path: Path, capsys
) -> None:
    slide = make_slide()
    out = tmp_path / "out"
    code = main([str(slide), "--out-dir", str(out), "--max-source-pixels", "1000"])
    assert code == 3
    assert (
        json.loads((out / "slide.inspection.json").read_text())["preview"]["status"]
        == "unsupported"
    )
    assert "preview" in capsys.readouterr().err.lower()


def test_module_entry_point_runs_as_subprocess(make_slide, tmp_path: Path) -> None:
    slide = make_slide()
    out = tmp_path / "out"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), str(slide), "--out-dir", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out / "slide.preview.png").is_file()
