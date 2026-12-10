"""Save real image crops for a few tiles chosen from a tiling manifest.

    python engine/tiling.py data/fixtures/tumor_002.tif --annotation data/fixtures/tumor_002.xml
    python engine/export_crops.py data/fixtures/tumor_002.tif data/tiles/tumor_002.tiles.csv

The tiling command only lists tile positions. This command reads a handful of those tiles from
the slide with the same multi-scale reader and writes them as PNG files, so a person can look at
them. Tile size, scales and pixel size come from the manifest's JSON report, so the crops are
exactly what the tiling run described.

Tiles are picked in groups (--per-group each, deterministic, row-major order breaks ties):
  tumor          the largest annotated tumor share (only when the run had an annotation)
  dense_tissue   the highest tissue fraction
  sparse_tissue  the lowest tissue fraction among kept tiles
  edge           kept tiles that reach past the slide edge at some scale (if there are any)
--tile-ids a_b,c_d exports exactly those tiles instead.

Writes to --out-dir (default: data/crops):
  <name>_<tile_id>_<scale>um.png   one crop per scale, all centred on the same point
  <name>_<tile_id>_montage.png     the scales side by side, labelled
  <name>.crops.json                which tiles were chosen and why, with sources and settings
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import openslide
from PIL import Image

from tiling import DEFAULT_MAX_READ_PIXELS, read_view

EXIT_BAD_INPUT = 2
DEFAULT_PER_GROUP = 2
HEADER_HEIGHT = 22
GAP = 4


def _load_manifest(manifest: Path) -> tuple[list[dict], dict]:
    if not manifest.is_file():
        raise ValueError(f"manifest not found: {manifest}")
    report_path = manifest.with_name(manifest.name.removesuffix(".csv") + ".json")
    if not report_path.is_file():
        raise ValueError(f"tiling report not found next to the manifest: {report_path.name}")
    with manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return rows, json.loads(report_path.read_text())


def _number(row: dict, key: str) -> float | None:
    text = row.get(key, "")
    return float(text) if text not in ("", None) else None


def choose_tiles(rows: list[dict], per_group: int) -> list[tuple[str, dict]]:
    """(reason, row) pairs. A tile appears once, under the first group that picks it."""
    chosen: list[tuple[str, dict]] = []
    taken: set[str] = set()

    def take(reason: str, ordered: list[dict]) -> None:
        count = 0
        for row in ordered:
            if count == per_group:
                break
            if row["tile_id"] not in taken:
                taken.add(row["tile_id"])
                chosen.append((reason, row))
                count += 1

    with_tumor = [r for r in rows if (_number(r, "tumor_area_fraction") or 0) > 0]
    take("tumor", sorted(with_tumor, key=lambda r: -_number(r, "tumor_area_fraction")))  # stable
    take("dense_tissue", sorted(rows, key=lambda r: -float(r["tissue_fraction"])))
    take("sparse_tissue", sorted(rows, key=lambda r: float(r["tissue_fraction"])))
    reaching_out = [r for r in rows if r["all_scales_in_bounds"] != "True"]
    take("edge", reaching_out)
    return chosen


def _montage(views: list[np.ndarray], scales: tuple[float, ...], tile_size: int) -> np.ndarray:
    height = HEADER_HEIGHT + tile_size
    width = len(views) * tile_size + (len(views) - 1) * GAP
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    for k, (view, scale) in enumerate(zip(views, scales, strict=True)):
        x = k * (tile_size + GAP)
        canvas[HEADER_HEIGHT:, x : x + tile_size] = view
        label = f"{scale:g} um/px ({tile_size * scale:g} um wide)"
        cv2.putText(
            canvas, label, (x + 2, HEADER_HEIGHT - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1
        )
    return canvas


def export(
    slide_path: Path,
    manifest: Path,
    out_dir: Path,
    per_group: int,
    tile_ids: list[str] | None,
    max_read_pixels: int,
) -> dict:
    rows, report = _load_manifest(manifest)
    if report["slide"]["file_name"] != slide_path.name:
        raise ValueError(f"manifest is for {report['slide']['file_name']}, not {slide_path.name}")
    if not rows:
        raise ValueError("manifest has no tiles")
    if tile_ids:
        by_id = {r["tile_id"]: r for r in rows}
        unknown = [t for t in tile_ids if t not in by_id]
        if unknown:
            raise ValueError(f"tile ids not in the manifest: {', '.join(unknown)}")
        picks = [("requested", by_id[t]) for t in tile_ids]
    else:
        picks = choose_tiles(rows, per_group)

    tile_size = report["parameters"]["tile_size"]
    scales = tuple(report["parameters"]["scales_um"])
    calibration = report["calibration"]
    um = (calibration["um_per_pixel_x"], calibration["um_per_pixel_y"])
    stem = slide_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    try:
        slide = openslide.OpenSlide(str(slide_path))
    except (openslide.OpenSlideError, OSError) as e:
        raise ValueError(f"{slide_path.name} is not a supported slide: {e}") from e
    with slide:
        for reason, row in picks:
            center = (float(row["center_x"]), float(row["center_y"]))
            views, files, levels = [], [], []
            for scale in scales:
                image, _, level = read_view(slide, center, tile_size, scale, um, max_read_pixels)
                name = f"{stem}_{row['tile_id']}_{scale:g}um.png"
                Image.fromarray(image).save(out_dir / name)
                views.append(image)
                files.append(name)
                levels.append(level)
            montage = f"{stem}_{row['tile_id']}_montage.png"
            Image.fromarray(_montage(views, scales, tile_size)).save(out_dir / montage)
            entries.append(
                {
                    "tile_id": row["tile_id"],
                    "reason": reason,
                    "center_x": center[0],
                    "center_y": center[1],
                    "tissue_fraction": float(row["tissue_fraction"]),
                    "tumor_area_fraction": _number(row, "tumor_area_fraction"),
                    "level_used": levels,
                    "files": files,
                    "montage": montage,
                }
            )

    index = {
        "schema_version": 1,
        "slide": slide_path.name,
        "manifest": manifest.name,
        "tile_size": tile_size,
        "scales_um": list(scales),
        "um_per_pixel": list(um),
        "coordinate_frame": report["coordinate_frame"],
        "tiles": entries,
    }
    (out_dir / f"{stem}.crops.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Save image crops for chosen manifest tiles.")
    parser.add_argument("slide", type=Path)
    parser.add_argument("manifest", type=Path, help="<name>.tiles.csv from tiling.py")
    parser.add_argument("--out-dir", type=Path, default=Path("data/crops"))
    parser.add_argument("--per-group", type=int, default=DEFAULT_PER_GROUP)
    parser.add_argument("--tile-ids", default=None, help="comma-separated, e.g. 65_167,66_167")
    parser.add_argument("--max-read-pixels", type=int, default=DEFAULT_MAX_READ_PIXELS)
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:
        return int(e.code or 0)
    if args.per_group < 1:
        print("error: --per-group must be at least 1", file=sys.stderr)
        return EXIT_BAD_INPUT
    ids = [t.strip() for t in args.tile_ids.split(",") if t.strip()] if args.tile_ids else None
    try:
        index = export(
            args.slide, args.manifest, args.out_dir, args.per_group, ids, args.max_read_pixels
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    for entry in index["tiles"]:
        print(f"{entry['reason']:14s} {entry['tile_id']:>10s}  {entry['montage']}")
    print(f"wrote {len(index['tiles'])} tiles to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
