"""Resolving one level-0 calibration from slide metadata, with the evidence kept."""

import pytest

from wsi import CalibrationError, level_um_per_pixel, resolve_calibration

SIZES = [(1000, 2000), (500, 1000), (250, 500)]

PIIM0 = "philips.PIIM_PIXEL_DATA_REPRESENTATION_SEQUENCE[0]"

# Mirrors the CAMELYON16 Philips slides: OpenSlide's mpp comes from the top-level (level-0)
# DICOM_PIXEL_SPACING in mm, while the pyramid-representation sequence says something slightly
# different for the same level-0 image.
PHILIPS = {
    "openslide.mpp-x": "0.24309399999999998",
    "openslide.mpp-y": "0.24309399999999998",
    "philips.DICOM_PIXEL_SPACING": '"0.000243094" "0.000243094"',
    f"{PIIM0}.DICOM_PIXEL_SPACING": '"0.000243902" "0.000243902"',
    f"{PIIM0}.PIIM_PIXEL_DATA_REPRESENTATION_COLUMNS": "1000",
    f"{PIIM0}.PIIM_PIXEL_DATA_REPRESENTATION_ROWS": "2000",
}


def test_philips_level0_spacing_is_adopted_and_the_other_value_is_kept() -> None:
    cal = resolve_calibration(PHILIPS, SIZES)
    assert cal["um_per_pixel_x"] == pytest.approx(0.243094)
    assert cal["um_per_pixel_y"] == pytest.approx(0.243094)
    assert cal["level"] == 0
    assert "philips.DICOM_PIXEL_SPACING" in cal["source"]
    (alt,) = cal["alternatives"]
    assert alt["source"].startswith(PIIM0)
    assert alt["um_per_pixel_x"] == pytest.approx(0.243902)
    assert alt["relative_difference_x"] == pytest.approx(0.243902 / 0.243094 - 1)
    assert cal["discrepancy"]["max_relative_difference"] == pytest.approx(0.003324, rel=1e-3)
    assert cal["rationale"]  # the reason is stored with the value


def test_checks_record_units_and_level_evidence() -> None:
    checks = resolve_calibration(PHILIPS, SIZES)["checks"]
    assert checks["dicom_spacing_matches_openslide_mpp"] is True  # mm to um conversion verified
    assert checks["alternative_describes_level0"] is True  # same pixel dimensions as level 0


def test_alternative_that_is_not_level0_is_flagged() -> None:
    props = dict(PHILIPS)
    props[f"{PIIM0}.PIIM_PIXEL_DATA_REPRESENTATION_COLUMNS"] = "999"
    cal = resolve_calibration(props, SIZES)
    assert cal["checks"]["alternative_describes_level0"] is False
    assert cal["um_per_pixel_x"] == pytest.approx(0.243094)


def test_agreeing_sources_report_no_discrepancy() -> None:
    props = {"openslide.mpp-x": "0.5", "openslide.mpp-y": "0.25"}
    cal = resolve_calibration(props, SIZES)
    assert (cal["um_per_pixel_x"], cal["um_per_pixel_y"]) == (0.5, 0.25)
    assert cal["alternatives"] == []
    assert cal["discrepancy"]["max_relative_difference"] == 0.0


def test_no_openslide_mpp_is_unresolved_even_if_a_candidate_exists() -> None:
    props = {f"{PIIM0}.DICOM_PIXEL_SPACING": '"0.0005" "0.0005"'}
    with pytest.raises(CalibrationError, match="no level-0 calibration"):
        resolve_calibration(props, SIZES)


def test_empty_properties_are_unresolved() -> None:
    with pytest.raises(CalibrationError):
        resolve_calibration({}, SIZES)


def test_top_level_dicom_disagreeing_with_openslide_is_unresolved() -> None:
    props = dict(PHILIPS, **{"philips.DICOM_PIXEL_SPACING": '"0.0005" "0.0005"'})
    with pytest.raises(CalibrationError, match="disagree"):
        resolve_calibration(props, SIZES)


@pytest.mark.parametrize("bad", ["0", "-1", "abc", "nan", "inf"])
def test_invalid_openslide_mpp_is_unresolved(bad: str) -> None:
    with pytest.raises(CalibrationError):
        resolve_calibration({"openslide.mpp-x": bad, "openslide.mpp-y": "0.5"}, SIZES)


def test_large_alternative_difference_is_unresolved() -> None:
    props = dict(PHILIPS)
    props[f"{PIIM0}.DICOM_PIXEL_SPACING"] = '"0.0005" "0.0005"'  # about 2x the primary value
    with pytest.raises(CalibrationError, match="discrepancy"):
        resolve_calibration(props, SIZES)


def test_stored_level_spacing_scales_the_level0_value_per_axis() -> None:
    cal = resolve_calibration({"openslide.mpp-x": "0.5", "openslide.mpp-y": "0.25"}, SIZES)
    assert level_um_per_pixel(cal, SIZES, 0) == (0.5, 0.25)
    assert level_um_per_pixel(cal, SIZES, 2) == pytest.approx((2.0, 1.0))
