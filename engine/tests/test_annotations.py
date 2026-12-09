from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point

from annotations import (
    Annotation,
    AnnotationError,
    check_annotations,
    load_asap_xml,
    rasterize_window,
    tumor_lesions,
)
from wsi import Window


def write_xml(path: Path, *annotations: tuple[str, str, str, list[tuple[float, float]]]) -> Path:
    """annotations: (name, type, group, points)."""
    parts = ["<ASAP_Annotations><Annotations>"]
    for name, kind, group, points in annotations:
        coords = "".join(
            f'<Coordinate Order="{i}" X="{x}" Y="{y}" />' for i, (x, y) in enumerate(points)
        )
        parts.append(
            f'<Annotation Name="{name}" Type="{kind}" PartOfGroup="{group}">'
            f"<Coordinates>{coords}</Coordinates></Annotation>"
        )
    parts.append("</Annotations><AnnotationGroups /></ASAP_Annotations>")
    path.write_text("".join(parts))
    return path


def square(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def tumor(*points: tuple[float, float]) -> Annotation:
    return Annotation("t", "Tumor", tuple(points))


def exclusion(*points: tuple[float, float]) -> Annotation:
    return Annotation("e", "Exclusion", tuple(points))


# --- loading -------------------------------------------------------------------------------


def test_loads_polygons_with_group_and_ordered_points(tmp_path: Path) -> None:
    xml = write_xml(
        tmp_path / "a.xml",
        ("Annotation 0", "Polygon", "Tumor", square(10, 20, 30, 40)),
        ("Annotation 1", "Polygon", "Exclusion", square(12, 22, 14, 24)),
    )
    anns = load_asap_xml(xml)
    assert [(a.name, a.group) for a in anns] == [
        ("Annotation 0", "Tumor"),
        ("Annotation 1", "Exclusion"),
    ]
    assert anns[0].points == ((10.0, 20.0), (30.0, 20.0), (30.0, 40.0), (10.0, 40.0))


def test_points_are_sorted_by_order_attribute(tmp_path: Path) -> None:
    xml = tmp_path / "a.xml"
    xml.write_text(
        '<ASAP_Annotations><Annotations><Annotation Name="a" Type="Polygon" PartOfGroup="Tumor">'
        '<Coordinates><Coordinate Order="2" X="5" Y="5"/><Coordinate Order="0" X="0" Y="0"/>'
        '<Coordinate Order="1" X="5" Y="0"/></Coordinates></Annotation></Annotations>'
        "</ASAP_Annotations>"
    )
    assert load_asap_xml(xml)[0].points == ((0.0, 0.0), (5.0, 0.0), (5.0, 5.0))


@pytest.mark.parametrize(
    ("kind", "group", "points", "message"),
    [
        ("Spline", "Tumor", square(0, 0, 5, 5), "Spline"),
        ("Polygon", "Mystery", square(0, 0, 5, 5), "Mystery"),
        ("Polygon", "Tumor", [(0, 0), (5, 5)], "at least 3"),
        ("Polygon", "Tumor", [(0, 0), (5, 0), (float("nan"), 5)], "finite"),
    ],
)
def test_unverifiable_annotations_are_rejected(
    tmp_path: Path, kind: str, group: str, points: list, message: str
) -> None:
    xml = write_xml(tmp_path / "a.xml", ("x", kind, group, points))
    with pytest.raises(AnnotationError, match=message):
        load_asap_xml(xml)


def test_malformed_wrong_root_and_missing_files_are_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.xml"
    bad.write_text("<ASAP_Annotations><Annotations>")
    with pytest.raises(AnnotationError, match="XML"):
        load_asap_xml(bad)
    other = tmp_path / "other.xml"
    other.write_text("<Something/>")
    with pytest.raises(AnnotationError, match="ASAP"):
        load_asap_xml(other)
    with pytest.raises(AnnotationError, match="does not exist"):
        load_asap_xml(tmp_path / "nope.xml")


def test_non_numeric_coordinate_is_rejected(tmp_path: Path) -> None:
    xml = tmp_path / "a.xml"
    xml.write_text(
        '<ASAP_Annotations><Annotations><Annotation Name="a" Type="Polygon" PartOfGroup="Tumor">'
        '<Coordinates><Coordinate Order="0" X="abc" Y="0"/></Coordinates></Annotation>'
        "</Annotations></ASAP_Annotations>"
    )
    with pytest.raises(AnnotationError, match="coordinate"):
        load_asap_xml(xml)


# --- checks --------------------------------------------------------------------------------


def test_check_reports_out_of_bounds_invalid_and_empty_polygons() -> None:
    ok = Annotation("ok", "Tumor", tuple(square(10, 10, 20, 20)))
    outside = Annotation("outside", "Tumor", tuple(square(90, 90, 120, 120)))
    bowtie = Annotation("bowtie", "Tumor", ((0, 0), (10, 10), (10, 0), (0, 10)))
    flat = Annotation("flat", "Tumor", ((0, 0), (5, 5), (10, 10)))
    issues = check_annotations([ok, outside, bowtie, flat], slide_size=(100, 100))
    found = {(i["annotation"], i["issue"]) for i in issues}
    assert found == {
        ("outside", "out_of_bounds"),
        ("bowtie", "invalid_geometry"),
        ("flat", "zero_area"),
    }


# --- rasterizing ---------------------------------------------------------------------------


def test_pixel_counts_only_when_its_center_is_inside() -> None:
    masks = rasterize_window([tumor(*square(10, 10, 20, 20))], Window(0, 0, 40, 40), (40, 40))
    assert masks.tumor.shape == (40, 40)  # (height, width), indexed [y, x]
    assert masks.tumor.dtype == bool
    assert masks.tumor.sum() == 100
    assert masks.tumor[10, 10] and masks.tumor[19, 19]
    assert not masks.tumor[9, 10] and not masks.tumor[20, 10] and not masks.tumor[10, 20]


def test_axes_are_not_swapped() -> None:
    masks = rasterize_window([tumor(*square(30, 2, 38, 6))], Window(0, 0, 40, 20), (40, 20))
    ys, xs = np.nonzero(masks.tumor)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (30, 37, 2, 5)


def test_output_resolution_may_differ_from_level0() -> None:
    # 4 level-0 units per output pixel: centres at 2, 6, 10, ...
    masks = rasterize_window([tumor(*square(8, 8, 24, 24))], Window(0, 0, 40, 40), (10, 10))
    assert masks.tumor.sum() == 16
    ys, xs = np.nonzero(masks.tumor)
    assert (xs.min(), xs.max()) == (2, 5)


def test_anisotropic_output_scale() -> None:
    masks = rasterize_window([tumor(*square(10, 4, 20, 8))], Window(0, 0, 40, 20), (20, 20))
    ys, xs = np.nonzero(masks.tumor)  # x: 2 units/pixel, y: 1 unit/pixel
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (5, 9, 4, 7)


def test_window_offset_is_respected() -> None:
    masks = rasterize_window(
        [tumor(*square(110, 110, 120, 120))], Window(100, 100, 140, 140), (40, 40)
    )
    assert masks.tumor.sum() == 100
    assert masks.tumor[10, 10]


def test_exclusion_cuts_tumor_but_is_still_known_supervision() -> None:
    anns = [tumor(*square(0, 0, 20, 20)), exclusion(*square(5, 5, 10, 10))]
    masks = rasterize_window(anns, Window(0, 0, 40, 40), (40, 40))
    assert masks.tumor.sum() == 400 - 25
    assert not masks.tumor[7, 7]
    assert masks.valid_supervision[7, 7]  # known non-tumor, not unknown
    assert masks.valid_supervision.sum() == 400


def test_unannotated_area_is_unknown_not_negative() -> None:
    masks = rasterize_window([tumor(*square(10, 10, 20, 20))], Window(0, 0, 40, 40), (40, 40))
    assert not masks.valid_supervision[30, 30]
    assert not masks.tumor[30, 30]


def test_window_without_annotations_is_all_false() -> None:
    masks = rasterize_window([tumor(*square(10, 10, 20, 20))], Window(100, 100, 140, 140), (40, 40))
    assert not masks.tumor.any() and not masks.valid_supervision.any()


def test_mask_area_matches_polygon_area() -> None:
    circle = Point(500, 500).buffer(300, quad_segs=64)
    ann = tumor(*list(circle.exterior.coords)[:-1])
    masks = rasterize_window([ann], Window(0, 0, 1000, 1000), (500, 500))  # 2 units per pixel
    assert masks.tumor.sum() * 4 == pytest.approx(circle.area, rel=0.01)


def test_self_intersecting_polygon_does_not_crash() -> None:
    bowtie = tumor((0, 0), (10, 10), (10, 0), (0, 10))
    masks = rasterize_window([bowtie], Window(0, 0, 10, 10), (10, 10))
    assert 0 < masks.tumor.sum() < 100


def test_output_size_is_capped_before_allocating() -> None:
    with pytest.raises(ValueError, match="max_pixels"):
        rasterize_window([], Window(0, 0, 10, 10), (5000, 5000), max_pixels=1_000_000)
    with pytest.raises(ValueError):
        rasterize_window([], Window(0, 0, 10, 10), (0, 10))


# --- overlay script ------------------------------------------------------------------------


def test_overlay_script_reports_matching_areas(make_slide, tmp_path: Path) -> None:
    import json

    from overlay_annotation import main

    slide = make_slide(level_sizes=((1500, 1000), (750, 500), (375, 250)))
    xml = write_xml(tmp_path / "s.xml", ("a", "Polygon", "Tumor", square(600, 300, 900, 500)))
    out = tmp_path / "out"
    assert main([str(slide), str(xml), "--out-dir", str(out)]) == 0
    report = json.loads((out / "slide.annotation_check.json").read_text())
    assert report["issues"] == []
    assert report["polygon_area_level0_px2"] == pytest.approx(60_000)
    for view in report["views"]:
        assert view["tumor_area_level0_px2"] == pytest.approx(60_000, rel=0.02)
        assert (out / view["file"]).is_file()


def test_overlay_script_rejects_bad_annotation(make_slide, tmp_path: Path, capsys) -> None:
    from overlay_annotation import main

    bad = tmp_path / "bad.xml"
    bad.write_text("<nope")
    assert main([str(make_slide()), str(bad), "--out-dir", str(tmp_path / "o")]) == 2
    assert "XML" in capsys.readouterr().err


# --- lesions: separate connected pieces of tumor ---------------------------------------------


def test_separate_polygons_are_separate_lesions() -> None:
    a = tumor(*square(0, 0, 10, 10))
    b = tumor(*square(100, 100, 102, 102))
    lesions = tumor_lesions([b, a])
    assert [round(lz.area) for lz in lesions] == [
        100,
        4,
    ]  # deterministic: by position, not input order


def test_overlapping_polygons_are_one_lesion() -> None:
    lesions = tumor_lesions([tumor(*square(0, 0, 10, 10)), tumor(*square(5, 5, 15, 15))])
    assert len(lesions) == 1
    assert lesions[0].area == pytest.approx(175)


def test_exclusion_is_removed_from_the_lesion() -> None:
    hole = Annotation("e", "Exclusion", tuple(square(2, 2, 4, 4)))
    (lesion,) = tumor_lesions([tumor(*square(0, 0, 10, 10)), hole])
    assert lesion.area == pytest.approx(96)


def test_exclusion_that_splits_a_polygon_gives_two_lesions() -> None:
    cut = Annotation("e", "Exclusion", tuple(square(4, -1, 6, 11)))
    assert len(tumor_lesions([tumor(*square(0, 0, 10, 10)), cut])) == 2


def test_no_tumor_means_no_lesions() -> None:
    assert tumor_lesions([]) == []
