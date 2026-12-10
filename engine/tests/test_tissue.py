import json
from pathlib import Path

import numpy as np
import pytest

from tissue import detect_tissue, main

GLASS = (245, 245, 245)
PINK = (200, 120, 180)  # saturated H&E-like tissue
PALE_PINK = (235, 200, 220)  # low-contrast tissue (capsule, fat edge)
GRAY = (120, 120, 120)  # scanner edge / dust: dark but unsaturated


def canvas(h: int = 200, w: int = 300) -> np.ndarray:
    img = np.empty((h, w, 3), np.uint8)
    img[:] = GLASS
    return img


def test_returns_boolean_mask_with_image_shape() -> None:
    img = canvas()
    img[50:150, 50:150] = PINK
    mask = detect_tissue(img)
    assert mask.shape == img.shape[:2] and mask.dtype == bool
    assert mask[100, 100] and not mask[10, 10]


def test_glass_only_slide_has_no_tissue() -> None:
    assert not detect_tissue(canvas()).any()


def test_unsaturated_dark_artifacts_are_not_tissue() -> None:
    img = canvas()
    img[:, :6] = GRAY  # dark scanner edge strip
    img[50:150, 100:200] = PINK
    mask = detect_tissue(img)
    assert not mask[:, :6].any()
    assert mask[100, 150]


def test_small_specks_are_removed_but_real_pieces_are_kept() -> None:
    img = canvas()
    img[20:23, 20:23] = PINK  # 9 px speck
    img[60:140, 100:200] = PINK
    mask = detect_tissue(img, min_object_pixels=50)
    assert not mask[21, 21]
    assert mask[100, 150]


def test_small_gaps_inside_tissue_are_closed() -> None:
    img = canvas()
    img[50:150, 50:250] = PINK
    img[98:101, 100:200] = GLASS  # thin tear
    assert detect_tissue(img, close_pixels=7)[99, 150]


def test_pale_tissue_is_kept_when_it_is_the_only_tissue() -> None:
    img = canvas()
    img[50:150, 50:250] = PALE_PINK
    assert detect_tissue(img)[100, 150]


def test_strong_and_pale_tissue_are_both_kept() -> None:
    img = canvas()
    img[20:80, 20:120] = PINK
    img[120:180, 150:280] = PALE_PINK
    mask = detect_tissue(img)
    assert mask[50, 70] and mask[150, 215]


def test_input_is_validated() -> None:
    with pytest.raises(ValueError, match="RGB"):
        detect_tissue(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        detect_tissue(np.zeros((10, 10, 3), np.float32))


# --- command ---------------------------------------------------------------------------------


def test_command_writes_mask_overlay_and_metrics(make_slide, tmp_path: Path) -> None:
    slide = make_slide()
    out = tmp_path / "out"
    assert main([str(slide), "--out-dir", str(out), "--max-source-pixels", "400000"]) == 0
    report = json.loads((out / "slide.tissue.json").read_text())
    assert report["status"] == "ok"
    t = report["mask"]["transform"]
    w, h = report["mask"]["width"], report["mask"]["height"]
    assert (w * t["scale_x"], h * t["scale_y"]) == (1500, 1000)  # maps back to level 0
    m = report["metrics"]
    assert 0 <= m["tissue_fraction"] <= 1
    assert m["tissue_area_level0_px2"] + m["rejected_area_level0_px2"] == pytest.approx(1500 * 1000)
    assert (out / "slide.tissue_mask.png").is_file()
    assert (out / "slide.tissue_overlay.png").is_file()


def test_command_reports_no_tissue_explicitly(tmp_path: Path, make_slide) -> None:
    # all-white synthetic slide: status must say so, not silently produce an empty mask
    import tifffile

    path = tmp_path / "white.tif"
    with tifffile.TiffWriter(path) as tw:
        for i, (w, h) in enumerate([(600, 400), (300, 200)]):
            tw.write(
                np.full((h, w, 3), 245, np.uint8),
                tile=(256, 256),
                photometric="rgb",
                subfiletype=0 if i == 0 else 1,
            )
    out = tmp_path / "out"
    assert main([str(path), "--out-dir", str(out)]) == 4
    report = json.loads((out / "white.tissue.json").read_text())
    assert report["status"] == "insufficient_tissue"
    assert report["metrics"]["tissue_fraction"] == 0


def test_command_with_annotation_reports_tumor_retention(make_slide, tmp_path: Path) -> None:
    from test_annotations import square, write_xml

    slide = make_slide()
    xml = write_xml(tmp_path / "s.xml", ("a", "Polygon", "Tumor", square(600, 300, 900, 500)))
    out = tmp_path / "out"
    assert (
        main(
            [
                str(slide),
                "--annotation",
                str(xml),
                "--out-dir",
                str(out),
                "--max-source-pixels",
                "400000",
            ]
        )
        == 0
    )
    m = json.loads((out / "slide.tissue.json").read_text())["metrics"]
    assert 0 <= m["tumor_retained_fraction"] <= 1
    assert m["tumor_area_level0_px2"] == pytest.approx(60_000, rel=0.05)


def test_bad_inputs_exit_2(tmp_path: Path, capsys) -> None:
    bogus = tmp_path / "bad.tif"
    bogus.write_text("nope")
    assert main([str(bogus), "--out-dir", str(tmp_path / "o")]) == 2
    assert "bad.tif" in capsys.readouterr().err


def test_small_pieces_far_from_the_main_tissue_are_dropped() -> None:
    img = canvas(600, 300)
    img[300:500, 50:250] = PINK  # main tissue
    img[10:16, 50:120] = PINK  # thin debris near the slide edge, well away from the tissue
    mask = detect_tissue(img, region_min_pixels=5000, region_margin_pixels=50)
    assert mask[400, 150]
    assert not mask[10:16, 50:120].any()


def test_small_pieces_near_the_main_tissue_are_kept() -> None:
    img = canvas(600, 300)
    img[300:500, 50:250] = PINK
    img[270:285, 100:130] = PINK  # fragment 15 px above the tissue: plausibly the same specimen
    mask = detect_tissue(img, region_min_pixels=5000, region_margin_pixels=50)
    assert mask[277, 115]


def test_large_pieces_are_never_dropped_for_being_far_apart() -> None:
    img = canvas(900, 300)
    img[10:110, 50:250] = PINK
    img[700:880, 50:250] = PINK
    mask = detect_tissue(img, region_min_pixels=5000, region_margin_pixels=20)
    assert mask[50, 150] and mask[800, 150]


def test_without_any_large_piece_all_small_pieces_are_kept() -> None:
    img = canvas(600, 300)
    img[10:30, 50:90] = PINK
    img[500:520, 200:240] = PINK
    mask = detect_tissue(img, region_min_pixels=5000, region_margin_pixels=20)
    assert mask[20, 70] and mask[510, 220]


def test_region_filter_can_be_disabled() -> None:
    img = canvas(600, 300)
    img[300:500, 50:250] = PINK
    img[10:16, 50:120] = PINK
    assert detect_tissue(img, region_min_pixels=0)[12, 80]
