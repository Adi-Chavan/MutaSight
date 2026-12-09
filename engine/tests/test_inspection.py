import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from mutasight.errors import InspectionError
from mutasight.inspection import inspect_slide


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
