"""The tiling command end to end on synthetic slides."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_annotations import square, write_xml

from tiling import main

TILE = ["--tile-size", "32", "--scales", "0.5,1,2"]  # 0.5 um is native on the synthetic slide


@pytest.fixture
def tissue_slide(make_slide) -> Path:
    """1500 x 1000 at 0.5 um/px: white glass with a stained block at x 300..900, y 200..700."""
    pixels = np.full((1000, 1500, 3), 255, dtype=np.uint8)
    pixels[200:700, 300:900] = (180, 90, 140)
    return make_slide(pixels=pixels)


@pytest.fixture
def annotation(tmp_path: Path) -> Path:
    big = ("big", "Polygon", "Tumor", square(400, 300, 600, 500))
    tiny = ("tiny", "Polygon", "Tumor", square(100, 100, 108, 108))  # on glass, outside tissue
    return write_xml(tmp_path / "t.xml", big, tiny)


def run(slide: Path, out: Path, *extra: str) -> int:
    return main([str(slide), "--out-dir", str(out), *TILE, "--read-tiles", "0", *extra])


def rows(out: Path, stem: str = "slide") -> list[dict]:
    with (out / f"{stem}.tiles.csv").open() as f:
        return list(csv.DictReader(f))


def report(out: Path, stem: str = "slide") -> dict:
    return json.loads((out / f"{stem}.tiles.json").read_text())


def test_writes_manifest_report_and_overlay(tissue_slide, tmp_path) -> None:
    out = tmp_path / "out"
    assert run(tissue_slide, out) == 0
    r, table = report(out), rows(out)
    assert r["status"] == "ok"
    assert r["calibration"]["um_per_pixel_x"] == pytest.approx(0.5)
    assert r["calibration"]["discrepancy"]["max_relative_difference"] == 0.0
    assert r["parameters"]["scales_um"] == [0.5, 1.0, 2.0]
    assert r["grid"]["cells_total"] == r["grid"]["nx"] * r["grid"]["ny"]
    assert r["tiles"]["kept"] == len(table) > 0
    assert 0 < r["tiles"]["kept_fraction_of_cells"] < 1
    with Image.open(out / "slide.tiles_overlay.png") as png:
        assert png.mode == "RGB"


def test_manifest_rows_are_on_the_grid_and_pass_the_tissue_filter(tissue_slide, tmp_path) -> None:
    out = tmp_path / "out"
    run(tissue_slide, out, "--min-tissue", "0.5")
    step = report(out)["grid"]["step_level0"]
    for row in rows(out):
        i, j = int(row["grid_i"]), int(row["grid_j"])
        assert float(row["x0"]) == i * step[0] and float(row["y0"]) == j * step[1]
        assert float(row["x1"]) - float(row["x0"]) == 32  # 32 px at 0.5 um on a 0.5 um slide
        assert float(row["tissue_fraction"]) >= 0.5
        assert float(row["center_x"]) == float(row["x0"]) + 16
        assert row["tile_id"] == f"{i}_{j}"
    ordered = [(int(r["grid_j"]), int(r["grid_i"])) for r in rows(out)]
    assert ordered == sorted(ordered)  # row-major, so the file is stable


def test_runs_are_reproducible(tissue_slide, tmp_path) -> None:
    run(tissue_slide, tmp_path / "a")
    run(tissue_slide, tmp_path / "b")
    assert (tmp_path / "a/slide.tiles.csv").read_bytes() == (
        tmp_path / "b/slide.tiles.csv"
    ).read_bytes()
    ra, rb = report(tmp_path / "a"), report(tmp_path / "b")
    ra.pop("run"), rb.pop("run")
    ra.pop("benchmark"), rb.pop("benchmark")
    assert ra == rb


def test_tile_size_and_stride_are_configurable(tissue_slide, tmp_path) -> None:
    run(tissue_slide, tmp_path / "a")
    run(tissue_slide, tmp_path / "b", "--stride", "16")
    assert report(tmp_path / "b")["tiles"]["kept"] > report(tmp_path / "a")["tiles"]["kept"] * 3


def test_small_lesion_miss_is_reported_alongside_high_pixel_retention(
    tissue_slide, annotation, tmp_path
) -> None:
    out = tmp_path / "out"
    assert run(tissue_slide, out, "--annotation", str(annotation)) == 0
    t = report(out)["tumor_retention"]
    assert t["lesions_total"] == 2
    assert t["lesions_missed"] == 1
    assert t["pixel_retained_fraction"] > 0.99  # 40000 of 40064 px^2
    by_area = sorted(t["per_lesion"], key=lambda lz: lz["area_level0_px2"])
    assert by_area[0]["tiles_kept"] == 0 and by_area[1]["retained_fraction"] == 1.0
    shares = [float(r["tumor_area_fraction"]) for r in rows(out)]  # filled when annotated
    assert sum(1 for v in shares if v > 0) == t["tumor_tiles_kept"]
    # the manifest's tumor area adds up to the area reported as retained
    footprint = report(out)["grid"]["footprint_level0"]
    assert sum(shares) * footprint[0] * footprint[1] == pytest.approx(t["retained_area_level0_px2"])


def test_without_annotation_there_is_no_retention_section(tissue_slide, tmp_path) -> None:
    run(tissue_slide, tmp_path / "out")
    assert "tumor_retention" not in report(tmp_path / "out")
    assert {r["tumor_area_fraction"] for r in rows(tmp_path / "out")} == {""}


def test_workload_and_coverage_are_reported(tissue_slide, tmp_path) -> None:
    run(tissue_slide, tmp_path / "out")
    r = report(tmp_path / "out")
    assert r["tissue"]["covered_by_kept_tiles_fraction"] > 0.99
    assert 0.2 < r["tiles"]["slide_area_covered_fraction"] < 0.4  # the block is 20% of the slide


def test_slide_without_tissue_gives_no_tiles_and_exit_4(make_slide, tmp_path) -> None:
    glass = make_slide(pixels=np.full((1000, 1500, 3), 255, dtype=np.uint8))
    assert run(glass, tmp_path / "out") == 4
    assert report(tmp_path / "out")["status"] == "no_tiles"
    assert rows(tmp_path / "out") == []


def test_unresolved_calibration_stops_with_exit_5(make_slide, tmp_path, capsys) -> None:
    slide = make_slide(mpp_x=None, mpp_y=None)
    assert run(slide, tmp_path / "out") == 5
    assert "calibration" in capsys.readouterr().err
    assert not (tmp_path / "out/slide.tiles.csv").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--scales", "0.25,1"],  # finer than native
        ["--scales", "2,1"],  # not increasing
        ["--scales", "a,b"],
        ["--scales", ""],
        ["--stride", "0"],
        ["--tile-size", "-5"],
        ["--min-tissue", "0"],
        ["--min-tissue", "1.5"],
        ["--boundary", "mirror"],
    ],
)
def test_bad_parameters_exit_2(tissue_slide, tmp_path, args, capsys) -> None:
    code = main([str(tissue_slide), "--out-dir", str(tmp_path / "o"), "--read-tiles", "0", *args])
    assert code == 2
    assert capsys.readouterr().err


def test_missing_slide_exits_2(tmp_path) -> None:
    assert main([str(tmp_path / "nope.tif"), "--out-dir", str(tmp_path)]) == 2


def test_preview_unsupported_exits_3(tissue_slide, tmp_path) -> None:
    assert run(tissue_slide, tmp_path / "o", "--max-source-pixels", "10") == 3


def test_read_benchmark_samples_a_deterministic_subset(tissue_slide, tmp_path) -> None:
    out = tmp_path / "out"
    main([str(tissue_slide), "--out-dir", str(out), *TILE, "--read-tiles", "5"])
    reads = report(out)["benchmark"]["reads"]
    assert reads["tiles_read"] == 5 and reads["scales"] == 3
    assert reads["seconds_total"] > 0 and reads["ms_per_tile_mean"] > 0
    assert reads["estimated_seconds_all_tiles"] == pytest.approx(
        reads["ms_per_tile_mean"] / 1000 * report(out)["tiles"]["kept"]
    )


def test_read_all_reads_every_kept_tile(tissue_slide, tmp_path) -> None:
    out = tmp_path / "out"
    main([str(tissue_slide), "--out-dir", str(out), *TILE, "--read-tiles", "all"])
    r = report(out)
    assert r["benchmark"]["reads"]["tiles_read"] == r["tiles"]["kept"]
    assert r["benchmark"]["reads"]["all_tiles"] is True


def test_benchmark_records_stage_times_and_peak_memory(tissue_slide, tmp_path) -> None:
    run(tissue_slide, tmp_path / "out")
    r = report(tmp_path / "out")
    assert {"preview_and_tissue", "grid_and_selection", "retention"} <= set(
        r["benchmark"]["stage_seconds"]
    )
    assert r["run"]["elapsed_seconds"] > 0 and r["run"]["peak_rss_mb"] > 0


def test_boundary_drop_is_applied(make_slide, tmp_path) -> None:
    pixels = np.full((1000, 1500, 3), 255, dtype=np.uint8)
    pixels[:, 1000:] = (180, 90, 140)  # tissue reaches the right edge
    slide = make_slide(pixels=pixels)
    run(slide, tmp_path / "pad", "--boundary", "pad")
    run(slide, tmp_path / "drop", "--boundary", "drop")
    pad, drop = report(tmp_path / "pad"), report(tmp_path / "drop")
    assert drop["tiles"]["kept"] < pad["tiles"]["kept"]
    w0, h0 = 1500, 1000
    half_fov = 32 * 2.0 / 0.5 / 2  # the 2 um view spans 128 level-0 px
    for row in rows(tmp_path / "drop"):
        assert half_fov <= float(row["center_x"]) <= w0 - half_fov
        assert half_fov <= float(row["center_y"]) <= h0 - half_fov
