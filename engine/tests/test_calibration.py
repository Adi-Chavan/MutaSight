import pytest

from mutasight.calibration import calibration_from_properties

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
    assert cal["x"].status == "reported"
    assert cal["x"].um_per_pixel == pytest.approx(0.5)
    assert cal["y"].um_per_pixel == pytest.approx(0.25)  # axes are independent


def test_unavailable_when_no_spacing_at_all() -> None:
    cal = calibration_from_properties({})
    for axis in "xy":
        assert cal[axis].status == "unavailable"
        assert cal[axis].um_per_pixel is None
        assert cal[axis].sources == []


@pytest.mark.parametrize("bad", ["0", "-0.5", "nan", "inf", "abc", ""])
def test_invalid_values_are_flagged_not_used(bad: str) -> None:
    cal = calibration_from_properties({"openslide.mpp-x": bad, "openslide.mpp-y": "0.5"})
    assert cal["x"].status == "invalid"
    assert cal["x"].um_per_pixel is None
    assert cal["y"].status == "reported"  # a bad X does not poison Y


def test_conflicting_sources_give_no_value_and_list_every_candidate() -> None:
    cal = calibration_from_properties(PHILIPS_CONFLICT)
    for axis in "xy":
        assert cal[axis].status == "conflicting"
        assert cal[axis].um_per_pixel is None
        values = sorted(s["um_per_pixel"] for s in cal[axis].sources)
        assert values == pytest.approx([0.243094, 0.243094, 0.243902])


def test_agreeing_vendor_sources_are_reported() -> None:
    props = dict(PHILIPS_CONFLICT)
    props["philips.PIIM_PIXEL_DATA_REPRESENTATION_SEQUENCE[0].DICOM_PIXEL_SPACING"] = (
        '"0.000243094" "0.000243094"'
    )
    cal = calibration_from_properties(props)
    assert cal["x"].status == "reported"
    assert cal["x"].um_per_pixel == pytest.approx(0.243094)


def test_dicom_pixel_spacing_is_row_then_column() -> None:
    # DICOM lists (row spacing = Y, column spacing = X), in millimetres.
    props = {
        "openslide.mpp-x": "0.5",
        "openslide.mpp-y": "0.25",
        "philips.DICOM_PIXEL_SPACING": '"0.00025" "0.0005"',
    }
    cal = calibration_from_properties(props)
    assert cal["x"].status == "reported"
    assert cal["y"].status == "reported"


def test_swapped_dicom_axes_are_detected_as_conflict() -> None:
    props = {
        "openslide.mpp-x": "0.5",
        "openslide.mpp-y": "0.25",
        "philips.DICOM_PIXEL_SPACING": '"0.0005" "0.00025"',
    }
    cal = calibration_from_properties(props)
    assert cal["x"].status == "conflicting"
    assert cal["y"].status == "conflicting"
