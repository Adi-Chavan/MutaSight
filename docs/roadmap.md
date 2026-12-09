# Roadmap

## 1. WSI inspection

**Status:** Next. The engine has no code, and the fixtures are absent from the workspace. The existing Python environment imports OpenSlide, its native library, and Pillow. Real-slide reads and performance remain unverified.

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
| **2. Spatial geometry and annotation processing · Planned** | After inspection, establish shared transforms and verify the real annotation's frame, units, semantics, and coverage. | Test axis order, rounding, noninteger downsampling, half-open bounds, and round trips. Manually check annotation overlays and rasterized sample-window masks against the tumor slide. Retain valid supervision separately. |
| **3. Tissue detection and multi-scale tiling · Planned** | Use the verified geometry and annotation mapping to evaluate a preview-based tissue mask, deterministic single-scale grid, then paired calibrated reads. | Save overlays and manifests. Check empty tissue, edge validity, reproducible coordinates, and shared physical centers. Record tumor/normal retention, verified background removal, rejected area, and workload. Benchmark elapsed time and peak RAM on both full preprocessing runs. |
| **4. Dataset engineering · Planned** | Expand beyond fixtures after preprocessing is repeatable. Establish versioned cohort and split manifests before sampling. | Verify slide and patient separation, duplicate checks, and reproducible sampled region lists. Establish simple class-balanced supervised sampling and preserve representative MIL bags. |
| **5. Pretrained classification and segmentation baselines · Planned** | Use fixed splits, extracted features, and valid tile supervision. | Reloadable checkpoints, independent validation results, aligned unseen-slide probability maps and lesion locations, recorded coverage, and a small-lesion retention review. |
| **6. Learned multi-scale attention · Planned** | Use paired tile inputs and the established single-scale baseline. | Compare pooling, gated MIL, fixed multi-scale fusion, and learned scale attention under controlled conditions. Report predictive and operational metrics and distinct attention outputs. |
| **7. Performance engineering and optimization · Planned** | Profile representative reader, feature extraction, and inference paths once baselines work. | Report latency, throughput, RAM, VRAM, and cost. Validate output equivalence or explicitly measure predictive/coverage effects before adopting changes. Native code requires a measured bottleneck. |
| **8. Django and React integration · Planned** | Integrate after result artifacts and execution semantics are stable. | Import a supported slide, inspect saved results, verify overlay alignment and disagreement reporting, and demonstrate one analysis at a time using a measured execution environment. |
| **9. Final evaluation and research documentation · Planned** | Freeze model, preprocessing, thresholds and protocols before independent held-out evaluation. | Reproduce metrics from versioned inputs and checkpoints. Report comparisons, failure cases, cost, coverage, generalization limits, and research attribution in the project deliverables. |

The [decision record](decisions.md) defines baseline candidates, optional experiments, and measurements that must precede final choices.
