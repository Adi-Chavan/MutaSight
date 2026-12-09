# Engine guide

How to set up and use the slide-processing engine in `engine/`. It runs on CPU, needs no Django and no trained model, and works on one slide at a time.

## What it does today

A whole-slide image (WSI) is a gigapixel microscope picture stored as a stack of the same image at several zoom levels (a pyramid). The engine currently does three things, each as a separate command:

1. **Inspect** a slide: write its metadata and a small preview picture.
2. **Check an annotation**: draw a dataset's hand-made tumor outline on the slide to confirm the coordinates line up.
3. **Find tissue**: mark where tissue is on the preview, so later steps ignore the blank glass.

Tiling, feature extraction and the models come in later milestones. See the [roadmap](roadmap.md).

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

A pixel is tissue when its colour saturation is at least 20 of 255. Glass has almost none. Small gaps are filled and specks under 100 preview pixels are dropped.

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success. |
| 2 | The slide or annotation is missing, unreadable or not supported. |
| 3 | No stored level fits the pixel limit, so no preview was made. |
| 4 | No tissue was found (`tissue.py` only). |

## Coordinates

All positions use the full-resolution slide ("level 0"). The origin is the upper-left corner, X points right and Y points down. A rectangle is half-open: it includes its left and top edges and excludes its right and bottom edges. A pixel (i, j) of a level that is `sx` by `sy` times smaller covers level-0 area `[i*sx, (i+1)*sx) x [j*sy, (j+1)*sy)`, and its centre is half a pixel in. Scale factors can differ per axis and need not be whole numbers. Every preview and mask records its own scale in the JSON, so any position maps back to level 0.

## Annotations

CAMELYON16 ships ASAP XML files. A `Tumor` polygon is tumor. An `Exclusion` polygon is non-tumor tissue cut out of a tumor polygon. Tumor = Tumor minus Exclusion. A mask pixel is tumor when its centre lies inside. **Valid supervision** is only where an annotation exists. Unannotated area is unknown, not normal. Confirmed normal slides supply the negatives. Only the requested window is rasterized, never a whole-slide mask.

## Files in `engine/`

| File | Role |
| --- | --- |
| `wsi.py` | Shared code: pixel-size calibration, level-0 geometry (`Window`, `plan_read`, `read_footprint`), bounded preview, checksum, errors. |
| `annotations.py` | Load ASAP XML, check polygons, rasterize a window. |
| `tissue.py` | Tissue mask and its metrics (command). |
| `inspect_slide.py` | Inspection (command). |
| `overlay_annotation.py` | Annotation overlay (command). |
| `tests/` | Pytest checks. |

## Tests

```sh
pytest                      # 71 unit tests on small synthetic slides, a few seconds
pytest -m real_slide -s     # runs the commands on the real fixtures and prints timings
ruff check engine && ruff format --check engine
```

## Known limits

- **Pixel size is unresolved on both fixtures.** `openslide.mpp` and the scanner's own pixel spacing give 0.243094 µm, and its level-0 record gives 0.243902 µm (0.3% apart). The inspector reports `conflicting` and no value, and calibrated reads must wait for a documented source.
- The tissue test uses colour only. Pale tissue such as fat can fall below the threshold, so it is checked against annotated tumor but not yet against a reviewed normal-tissue reference.
- Only the Philips-format CAMELYON16 TIFFs have been tried. OpenSlide supports other formats, but they are untested here.
