# Roadmap

## 1. WSI inspection

**Status:** Implemented, pending maintainer review. `python engine/inspect_slide.py SLIDE [--out-dir DIR]` (`engine/inspect_slide.py`, shared helpers in `engine/wsi.py`) writes the JSON and PNG. 30 unit and CLI tests pass on synthetic pyramids. The fixtures `tumor_002.tif` (with `tumor_002.xml`) and `normal_004.tif` were downloaded to the Git-ignored `data/fixtures/` and match the official CAMELYON16 MD5 list. Run `pytest -m real_slide -s` to repeat the real-slide runs.

**Real-slide results (local CPU, Python 3.14.10, OpenSlide 4.0.1, 7 GB RAM laptop):**

| Slide | Levels | Level 0 | Preview (level 5, default 25M-pixel cap) | Wall time | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| `tumor_002` | 10 | 97,792 × 219,648 | 3,056 × 6,864 from 3,056 × 6,864 decoded | 2.9 s | 247 MB |
| `normal_004` | 10 | 96,256 × 218,624 | 3,008 × 6,832 from 3,008 × 6,832 decoded | 2.1 s | 243 MB |

Both previews were inspected by eye and show tissue on glass with scanner-edge artifacts. A level-0 window read at the mapped coordinates best matched the preview at zero shift on both slides. Both slides report **conflicting calibration**: `openslide.mpp` and `philips.DICOM_PIXEL_SPACING` give 0.243094 µm, and the Philips level-0 representation gives 0.243902 µm (0.3% apart). The tool reports no spacing for them. Each slide's `normal`/`tumor` identity rests on its dataset name only, since masks have not been checked. Not yet tested: other scanner formats, and slides with missing calibration (covered by synthetic tests only).

**Objective:** Deliver one standalone CPU command that inspects a single slide and produces portable metadata and a bounded RGB preview.

**Dependencies:** Check available disk and RAM, Python and native-reader compatibility, and the verified source. Select one annotated CAMELYON16 tumor TIFF with its matching annotation and one confirmed normal TIFF, check object sizes and slide identities, and acquire only those files outside Git. Access to the official public bucket inventory was interrupted before fixture selection. [CAMELYON dataset registry](https://registry.opendata.aws/camelyon/)

**Deliverables**

1. JSON with slide identity, a streaming file checksum, every pyramid level's dimensions and reported downsampling factor, available scanner properties, per-axis calibration values and status, preview dimensions and level-0 transform. Represent unavailable metadata explicitly.
2. RGB PNG from a stored pyramid level. Enforce a configurable limit on source pixels before the read and allow for intermediate buffers. Report unsupported preview requests explicitly. Consider chunked preview generation only if fixtures require it.
3. Focused Pytest checks for metadata and calibration handling, coordinate mapping, and enforcing the read cap before decoding. Include an unsupported input case and exercise the real CLI on both fixtures.

**Acceptance:** Both slides yield parseable metadata and manually inspected previews. A test verifies the read cap and failure case, and metadata can map preview coordinates to level 0. Report the commands, decoded and output dimensions, elapsed time, and peak process RAM for each real run. The command uses CPU and runs independently of Django and trained models.

## 2–9. Following milestones

| Milestone and status | Objective and dependencies | Deliverables and measurable acceptance |
| --- | --- | --- |
| **2. Spatial geometry and annotation processing · Complete** | After inspection, establish shared transforms and verify the real annotation's frame, units, semantics, and coverage. | Geometry helpers in `engine/wsi.py` and annotation loading and window rasterization in `engine/annotations.py`, with 29 tests (axis order, rounding, noninteger downsampling, half-open bounds, round trips, exclusions, unknown vs known labels). `python engine/overlay_annotation.py SLIDE XML` writes overlay PNGs and a JSON check. **Real result on `tumor_002`:** one Tumor polygon with 866 points, no Exclusion, no issues, all points inside the slide. Rasterized area 958,204 px² against polygon area 958,449 px² (0.03% apart). Frame check: only the coordinates as given (level 0, origin top-left) land on tissue (mean gray 205, versus 241 to 248 for X, Y or both axes flipped). Moving the polygon 1,500 px right lands on glass (gray 245). The overlays (`data/inspection/tumor_002.annotation_*.png`) were viewed: the outline follows a small cluster of large pale cells with big round nuclei in the capsule, distinct from the surrounding small dark lymphocytes. That is a visual plausibility check by the engineer, not a pathology review. The lesion is small and hard to see at low zoom. |
| **3. Tissue detection and multi-scale tiling · In progress** | Use the verified geometry and annotation mapping to evaluate a preview-based tissue mask, deterministic single-scale grid, then paired calibrated reads. | Save overlays and manifests. Check empty tissue, edge validity, reproducible coordinates, and shared physical centers. Record tumor/normal retention, verified background removal, rejected area, and workload. Benchmark elapsed time and peak RAM on both full preprocessing runs. **Progress:** the preview-based tissue mask is done (`engine/tissue.py SLIDE [--annotation XML]`, 12 tests): saturation of at least 20 on the preview, closing, specks under 100 preview pixels removed. Real results at level 5 (32x), local CPU: `tumor_002` has 4.2% tissue in 109 pieces, so 95.8% of the area is rejected, and 99.46% of tumor pixels are retained (5 of 933 mask-grid pixels rejected). `normal_004` has 1.3% tissue in 48 pieces. Each run takes 1 to 1.3 s and peaks at about 400 MB. The tissue fraction is stable for thresholds of 8 to 40 (1.8% to 1.0% on `normal_004`). **Not yet done:** visual review of `data/inspection/*.tissue_overlay.png` for rejected tissue and removed glass, a reviewed normal-tissue reference, the calibration decision, the deterministic tile grid, paired multi-scale reads, and the full-preprocessing benchmark. |
| **4. Dataset engineering · Planned** | Expand beyond fixtures after preprocessing is repeatable. Establish versioned cohort and split manifests before sampling. | Verify slide and patient separation, duplicate checks, and reproducible sampled region lists. Establish simple class-balanced supervised sampling and preserve representative MIL bags. |
| **5. Pretrained classification and segmentation baselines · Planned** | Use fixed splits, extracted features, and valid tile supervision. | Reloadable checkpoints, independent validation results, aligned unseen-slide probability maps and lesion locations, recorded coverage, and a small-lesion retention review. |
| **6. Learned multi-scale attention · Planned** | Use paired tile inputs and the established single-scale baseline. | Compare pooling, gated MIL, fixed multi-scale fusion, and learned scale attention under controlled conditions. Report predictive and operational metrics and distinct attention outputs. |
| **7. Performance engineering and optimization · Planned** | Profile representative reader, feature extraction, and inference paths once baselines work. | Report latency, throughput, RAM, VRAM, and cost. Validate output equivalence or explicitly measure predictive/coverage effects before adopting changes. Native code requires a measured bottleneck. |
| **8. Django and React integration · Planned** | Integrate after result artifacts and execution semantics are stable. | Import a supported slide, inspect saved results, verify overlay alignment and disagreement reporting, and demonstrate one analysis at a time using a measured execution environment. |
| **9. Final evaluation and research documentation · Planned** | Freeze model, preprocessing, thresholds and protocols before independent held-out evaluation. | Reproduce metrics from versioned inputs and checkpoints. Report comparisons, failure cases, cost, coverage, generalization limits, and research attribution in the project deliverables. |

The [decision record](decisions.md) defines baseline candidates, optional experiments, and measurements that must precede final choices.
