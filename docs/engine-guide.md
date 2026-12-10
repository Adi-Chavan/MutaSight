# Engine guide

How to set up and use the slide-processing engine in `engine/`. It runs on CPU, needs no Django and no trained model, and works on one slide at a time.

## What it does today

A whole-slide image (WSI) is a gigapixel microscope picture stored as a stack of the same image at several zoom levels (a pyramid). The engine currently does five things, each as a separate command:

1. **Inspect** a slide: write its metadata and a small preview picture.
2. **Check an annotation**: draw a dataset's hand-made tumor outline on the slide to confirm the coordinates line up.
3. **Find tissue**: mark where tissue is on the preview, so later steps ignore the blank glass.
4. **Tile**: lay a fixed grid over the slide, keep the tiles that contain tissue, and save them as a list. Each tile can then be read at several zoom levels that share one centre.
5. **Export crops**: save a few chosen tiles as PNG images at every scale, so a person can look at what the models will see.

Feature extraction and the models come in later milestones. See the [roadmap](roadmap.md).

## Setup

From the repository root, use a Python 3.14 virtual environment (`venv/`):

```sh
python3.14 -m venv venv        # only if venv/ does not exist
source venv/bin/activate
pip install openslide-python openslide-bin Pillow numpy opencv-python-headless shapely
pip install pytest ruff tifffile    # development tools
```

### Test data

The development fixtures are two CAMELYON16 slides and one annotation. They are about 2.7 GB, stay out of Git, and live in `data/fixtures/`. The bucket is public, so no account is needed.

```sh
cd data/fixtures
aws s3 cp --no-sign-request s3://camelyon-dataset/CAMELYON16/annotations/tumor_002.xml .
aws s3 cp --no-sign-request s3://camelyon-dataset/CAMELYON16/checksums.md5 .
aws s3 cp --no-sign-request s3://camelyon-dataset/CAMELYON16/images/normal_004.tif .
aws s3 cp --no-sign-request s3://camelyon-dataset/CAMELYON16/images/tumor_002.tif .
grep -E "\*(annotations|images)/(tumor_002\.(tif|xml)|normal_004\.tif)" checksums.md5 \
  | sed -E 's#\*(annotations|images)/#*#' | md5sum -c -
```

`tumor_002` has an exhaustive annotation: one small tumor area. `normal_004` is named "normal" in the dataset, but its identity is not yet checked against the mask files.

## Commands

Run all commands from the repository root. Output goes to `data/inspection/` (Git-ignored) unless you pass `--out-dir`.

### 1. Inspect a slide

```sh
python engine/inspect_slide.py data/fixtures/tumor_002.tif
```

| Output | Contents |
| --- | --- |
| `<name>.inspection.json` | File name, size and SHA-256. Every pyramid level's size and downsampling. Scanner properties. Pixel size per axis with a status. The preview's transform back to full resolution. Run time, peak memory and software versions. |
| `<name>.preview.png` | RGB picture of the whole slide, read from one stored level. |

`--max-source-pixels N` sets the most pixels the command may read for the preview (default 25 million, about 200 MB of memory). The limit is checked before any pixel is read. If no level fits, the JSON is still written and the command exits with code 3.

### 2. Check an annotation

```sh
python engine/overlay_annotation.py data/fixtures/tumor_002.tif data/fixtures/tumor_002.xml
```

Writes `<name>.annotation_zoom.png` and `<name>.annotation_context.png`, each showing the raw pixels on the left and the tumor outline on the right, plus `<name>.annotation_check.json` with issues and areas. The pictures show where the outline lands. They cannot show that the outlined tissue is tumor, which comes from the dataset's authors.

### 3. Find tissue

```sh
python engine/tissue.py data/fixtures/tumor_002.tif --annotation data/fixtures/tumor_002.xml
python engine/tissue.py data/fixtures/normal_004.tif
```

| Output | Contents |
| --- | --- |
| `<name>.tissue_mask.png` | Black and white: white is tissue. |
| `<name>.tissue_overlay.png` | Shrunken slide with a green outline around tissue. With `--annotation`, a blue circle marks the tumor. |
| `<name>.tissue.json` | Status, parameters, the mask's transform, tissue and rejected area, and (with an annotation) how much tumor stays inside the tissue mask. |

A pixel is tissue when its colour saturation is at least 20 of 255. Glass has almost none. Small gaps are filled and specks under 100 preview pixels are dropped. A small piece (under 5,000 preview pixels) that lies entirely outside the box around the main tissue, grown by 300 preview pixels (about 2.3 mm), is dropped too. This removes debris along the scanner edge and slide border. A slide with no main-tissue piece is left alone, so a very small specimen is not emptied.

### 4. Tile a slide

```sh
python engine/tiling.py data/fixtures/tumor_002.tif --annotation data/fixtures/tumor_002.xml
python engine/tiling.py data/fixtures/normal_004.tif
```

Output goes to `data/tiles/` (Git-ignored).

| Output | Contents |
| --- | --- |
| `<name>.tiles.csv` | One row per kept tile: id, grid position, level-0 footprint and centre, tissue share, share on the slide, and (with an annotation) the tumor share of the tile. Rows are in a fixed order, so repeated runs give identical bytes. |
| `<name>.tiles.json` | Parameters, the calibration used with its alternatives and discrepancy, grid, tissue and tile counts, tumor retention, stage times, read benchmark, peak memory, software versions. |
| `<name>.tiles_overlay.png` | Shrunken slide with a green box on every kept tile. With `--annotation`, each lesion is outlined and circled: blue if a kept tile covers any of it, magenta if it was missed. |

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--tile-size` | 256 | Output pixels per side, the same for every scale. |
| `--stride` | tile size | Output pixels between tile origins. Smaller than the tile size overlaps tiles. |
| `--scales` | `0.5,2,8` | Micrometres per pixel of each view, finest first. The first scale defines the grid. Values finer than the slide's own resolution are refused. |
| `--min-tissue` | 0.1 | Smallest share of a tile that must be tissue. |
| `--boundary` | `pad` | `pad` keeps tiles that hang over the slide edge and fills the missing area with white. `drop` keeps only tiles whose views at every scale lie fully on the slide. |
| `--read-tiles` | 64 | Tiles to read for the time and memory benchmark: a number, `0`, or `all`. |

How it works:

- **Grid.** Tile (i, j) starts at `(i * step_x, j * step_y)` in level-0 pixels, where `step = stride * scale / um_per_pixel`. Coordinates are multiplied from the index, so they never drift. Tiles whose footprint is not a whole number of pixels are fine.
- **Tissue filter.** A tile is kept when at least `--min-tissue` of its footprint is on the tissue mask. Area off the slide counts as not tissue.
- **Reading a tile.** Every scale of a tile has the same centre and the same number of output pixels. A larger scale shows more tissue. Each output pixel is placed at its exact physical position, then sampled with bilinear interpolation from the coarsest stored level that is at least as fine as the scale.
- **Padding.** Output pixels that fall off the slide are white, and a separate `valid` mask marks them. Blank (unscanned) pixels inside the slide are white too, but stay valid.
- **Tumor retention.** Reported two ways. Pixel retention is the share of tumor area covered by kept tiles. Lesion retention lists each connected piece of tumor with its size in µm, the share covered, and how many tiles touch it. A lesion is missed when no kept tile covers any of it. High pixel retention can hide a missed small lesion, so check both.

### 5. Export crops

The tiling command only lists positions. This command reads a few of those tiles from the slide and saves them as pictures.

```sh
python engine/export_crops.py data/fixtures/tumor_002.tif data/tiles/tumor_002.tiles.csv
python engine/export_crops.py data/fixtures/normal_004.tif data/tiles/normal_004.tiles.csv --per-group 3
python engine/export_crops.py SLIDE MANIFEST --tile-ids 89_196,60_171   # exactly these tiles
```

Tile size, scales and pixel size come from the manifest's JSON report, so the crops match the tiling run. It picks `--per-group` tiles (default 2) from each group: the largest tumor share (only when the run had an annotation), the most tissue, the least tissue among kept tiles, and tiles that reach past the slide edge (if any). Ties break in manifest order, so two runs choose the same tiles.

Outputs go to `data/crops/`: one PNG per tile and scale (`<name>_<tile_id>_<scale>um.png`), a labelled side-by-side `<name>_<tile_id>_montage.png`, and `<name>.crops.json` with the choice, reasons, centres and stored level used. The crops are the same pixels `read_view` returns. This is for inspection and demos. Training will read tiles from the slide or from extracted features, and the choice between them is still open.

### Pixel size

The commands use the pixel size of level 0, read as follows. OpenSlide's `mpp` is adopted (for Philips slides it equals the top-level `DICOM_PIXEL_SPACING`, which the file stores in millimetres, row then column). The scanner's pyramid record for level 0 (`PIIM...[0]`) gives a slightly different number. It is kept as an alternative with its difference, and the run stops if it differs by more than 2%. If `mpp` is missing or disagrees with the top-level spacing, the commands stop with exit code 5 and ask for a documented source. Spacing for other levels is the level-0 value times that level's downsampling. No dataset-wide value is built in. `inspect_slide.py` writes the result as `calibration_resolution`.

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success. |
| 2 | The slide, annotation or an option is missing, unreadable, invalid or not supported. |
| 3 | No stored level fits the pixel limit, so no preview was made. |
| 4 | No tissue was found (`tissue.py`), or no tile passed the tissue filter (`tiling.py`). |
| 5 | No trustworthy pixel size could be resolved (`tiling.py`). |

## Coordinates

All positions use the full-resolution slide ("level 0"). The origin is the upper-left corner, X points right and Y points down. A rectangle is half-open: it includes its left and top edges and excludes its right and bottom edges. A pixel (i, j) of a level that is `sx` by `sy` times smaller covers level-0 area `[i*sx, (i+1)*sx) x [j*sy, (j+1)*sy)`, and its centre is half a pixel in. Scale factors can differ per axis and need not be whole numbers. Every preview and mask records its own scale in the JSON, so any position maps back to level 0.

## Annotations

CAMELYON16 ships ASAP XML files. A `Tumor` polygon is tumor. An `Exclusion` polygon is non-tumor tissue cut out of a tumor polygon. Tumor = Tumor minus Exclusion. A mask pixel is tumor when its centre lies inside. **Valid supervision** is only where an annotation exists. Unannotated area is unknown, not normal. Confirmed normal slides supply the negatives. Only the requested window is rasterized, never a whole-slide mask.

## Files in `engine/`

| File | Role |
| --- | --- |
| `wsi.py` | Shared code: pixel-size calibration, level-0 geometry (`Window`, `plan_read`, `read_footprint`), bounded preview, checksum, errors. |
| `annotations.py` | Load ASAP XML, check polygons, split tumor into lesions, rasterize a window. |
| `tissue.py` | Tissue mask and its metrics (command). |
| `tiling.py` | Tile grid, tissue filter, tumor retention, multi-scale reads and the benchmark (command). |
| `export_crops.py` | Save PNG crops and montages for chosen tiles (command). |
| `inspect_slide.py` | Inspection (command). |
| `overlay_annotation.py` | Annotation overlay (command). |
| `tests/` | Pytest checks. |

## Tests

```sh
pytest                      # 173 unit tests on small synthetic slides, a few seconds
pytest -m real_slide -s     # runs the commands on the real fixtures and prints timings
ruff check engine && ruff format --check engine
```

## Known limits

- **Pixel size comes from slide metadata only.** Both fixtures resolve to 0.243094 µm. The scanner's level-0 record says 0.243902 µm (0.33% apart). CAMELYON16 publishes no exact pixel size, so the true value is unknown. A 0.33% error shifts a 128 µm field of view by about 0.4 µm.
- **Tile size, scales, tissue threshold and boundary policy are provisional defaults.** They are not tuned.
- **Lesion retention rests on one lesion** in the only annotated fixture. The code and tests cover many lesions, but the real data cannot show a missed small lesion.
- Views are resampled bilinearly from a stored level that can be up to 2x finer than the requested scale, which can alias fine texture. Resampling methods have not been compared.
- The tissue test uses colour only. Pale tissue such as fat can fall below the threshold, so it is checked against annotated tumor but not yet against a reviewed normal-tissue reference.
- Only the Philips-format CAMELYON16 TIFFs have been tried. OpenSlide supports other formats, but they are untested here.
