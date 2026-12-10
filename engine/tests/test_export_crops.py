"""Exporting real image crops for tiles chosen from a tiling manifest."""

import csv
import json
from pathlib import Path

import numpy as np
import openslide
import pytest
from PIL import Image
from test_annotations import square, write_xml

from export_crops import main
from tiling import main as tiling_main
from tiling import read_view

TILE = 32
SCALES = "0.5,1,2"


@pytest.fixture
def tissue_slide(make_slide) -> Path:
    """1500 x 1000 at 0.5 um/px: glass with a stained block at x 300..900, y 200..700."""
    pixels = np.full((1000, 1500, 3), 255, dtype=np.uint8)
    pixels[200:700, 300:900] = (180, 90, 140)
    pixels[200:700, 300:900, 0] = np.linspace(120, 230, 600).astype(np.uint8)  # varies along x
    return make_slide(pixels=pixels)


@pytest.fixture
def tiled(tissue_slide: Path, tmp_path: Path) -> Path:
    """Run the tiling command with an annotation; returns the manifest CSV."""
    xml = write_xml(tmp_path / "t.xml", ("big", "Polygon", "Tumor", square(400, 300, 600, 500)))
    out = tmp_path / "tiles"
    code = tiling_main(
        [str(tissue_slide), "--annotation", str(xml), "--out-dir", str(out)]
        + ["--tile-size", str(TILE), "--scales", SCALES, "--read-tiles", "0"]
    )
    assert code == 0
    return out / "slide.tiles.csv"


def export(slide: Path, manifest: Path, out: Path, *extra: str) -> int:
    return main([str(slide), str(manifest), "--out-dir", str(out), *extra])


def index(out: Path) -> dict:
    return json.loads((out / "slide.crops.json").read_text())


def manifest_rows(manifest: Path) -> list[dict]:
    with manifest.open() as f:
        return list(csv.DictReader(f))


def test_writes_one_png_per_scale_and_a_montage_for_each_chosen_tile(
    tissue_slide: Path, tiled: Path, tmp_path: Path
) -> None:
    out = tmp_path / "crops"
    assert export(tissue_slide, tiled, out, "--per-group", "1") == 0
    entries = index(out)["tiles"]
    assert entries
    for entry in entries:
        for scale in (0.5, 1.0, 2.0):
            png = out / f"slide_{entry['tile_id']}_{scale:g}um.png"
            assert Image.open(png).size == (TILE, TILE)
        assert (out / f"slide_{entry['tile_id']}_montage.png").exists()


def test_crop_pixels_equal_a_direct_multi_scale_read(
    tissue_slide: Path, tiled: Path, tmp_path: Path
) -> None:
    out = tmp_path / "crops"
    export(tissue_slide, tiled, out, "--per-group", "1")
    entry = index(out)["tiles"][0]
    row = next(r for r in manifest_rows(tiled) if r["tile_id"] == entry["tile_id"])
    center = (float(row["center_x"]), float(row["center_y"]))
    with openslide.OpenSlide(str(tissue_slide)) as slide:
        expected, _, _ = read_view(slide, center, TILE, 1.0, (0.5, 0.5))
    saved = np.asarray(Image.open(out / f"slide_{entry['tile_id']}_1um.png").convert("RGB"))
    assert np.array_equal(saved, expected)


def test_tumor_tile_is_picked_by_largest_tumor_share(
    tissue_slide: Path, tiled: Path, tmp_path: Path
) -> None:
    out = tmp_path / "crops"
    export(tissue_slide, tiled, out, "--per-group", "1")
    tumor = [e for e in index(out)["tiles"] if e["reason"] == "tumor"]
    rows = manifest_rows(tiled)
    best = max(float(r["tumor_area_fraction"] or 0) for r in rows)
    assert best > 0
    assert len(tumor) == 1
    row = next(r for r in rows if r["tile_id"] == tumor[0]["tile_id"])
    assert float(row["tumor_area_fraction"]) == best


def test_groups_cover_dense_and_sparse_tissue(
    tissue_slide: Path, tiled: Path, tmp_path: Path
) -> None:
    out = tmp_path / "crops"
    export(tissue_slide, tiled, out, "--per-group", "1")
    by_reason = {e["reason"]: e for e in index(out)["tiles"]}
    assert {"tumor", "dense_tissue", "sparse_tissue"} <= set(by_reason)
    assert (
        by_reason["dense_tissue"]["tissue_fraction"]
        >= by_reason["sparse_tissue"]["tissue_fraction"]
    )


def test_without_an_annotation_there_is_no_tumor_group(tissue_slide: Path, tmp_path: Path) -> None:
    out = tmp_path / "tiles"
    tiling_main(
        [str(tissue_slide), "--out-dir", str(out), "--tile-size", str(TILE)]
        + ["--scales", SCALES, "--read-tiles", "0"]
    )
    crops = tmp_path / "crops"
    assert export(tissue_slide, out / "slide.tiles.csv", crops, "--per-group", "1") == 0
    assert "tumor" not in {e["reason"] for e in index(crops)["tiles"]}


def test_choice_is_deterministic(tissue_slide: Path, tiled: Path, tmp_path: Path) -> None:
    export(tissue_slide, tiled, tmp_path / "a", "--per-group", "2")
    export(tissue_slide, tiled, tmp_path / "b", "--per-group", "2")
    assert [e["tile_id"] for e in index(tmp_path / "a")["tiles"]] == [
        e["tile_id"] for e in index(tmp_path / "b")["tiles"]
    ]


def test_explicit_tile_ids_override_the_automatic_choice(
    tissue_slide: Path, tiled: Path, tmp_path: Path
) -> None:
    wanted = manifest_rows(tiled)[3]["tile_id"]
    out = tmp_path / "crops"
    assert export(tissue_slide, tiled, out, "--tile-ids", wanted) == 0
    assert [e["tile_id"] for e in index(out)["tiles"]] == [wanted]


def test_unknown_tile_id_is_rejected(tissue_slide: Path, tiled: Path, tmp_path: Path) -> None:
    assert export(tissue_slide, tiled, tmp_path / "crops", "--tile-ids", "9999_9999") == 2


def test_manifest_for_another_slide_is_rejected(make_slide, tiled: Path, tmp_path: Path) -> None:
    other = make_slide(name="other.tif")
    assert export(other, tiled, tmp_path / "crops") == 2


def test_missing_manifest_is_a_bad_input_error(tissue_slide: Path, tmp_path: Path) -> None:
    assert export(tissue_slide, tmp_path / "nope.tiles.csv", tmp_path / "crops") == 2


def test_index_records_how_to_reproduce_each_crop(
    tissue_slide: Path, tiled: Path, tmp_path: Path
) -> None:
    out = tmp_path / "crops"
    export(tissue_slide, tiled, out, "--per-group", "1")
    data = index(out)
    assert data["tile_size"] == TILE and data["scales_um"] == [0.5, 1.0, 2.0]
    assert data["um_per_pixel"] == [0.5, 0.5]
    entry = data["tiles"][0]
    assert {"tile_id", "reason", "center_x", "center_y", "level_used", "files"} <= set(entry)
