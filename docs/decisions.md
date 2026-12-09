# Decisions

Q1–Q24 refer to the completed architecture review. [CONTEXT.md](../CONTEXT.md) holds the full locked contracts. The entries below record why we chose them, the alternatives and trade-offs, and what evidence could change a provisional choice. Revising a locked requirement requires an explicit project decision.

## Locked requirement

| Decisions | Choice and rationale | Trade-off and revisit condition |
| --- | --- | --- |
| Q1, Q2, Q24 · First milestone | Use one annotated CAMELYON16 tumor TIFF and one confirmed normal TIFF to verify a standalone CPU inspection command. Two fixtures expose real reader behavior on both slide classes while limiting storage. | Synthetic fixtures supplement real runs. Broader format support and bulk acquisition come later if required. The [inspection acceptance criteria](roadmap.md#1-wsi-inspection) define completion. |
| Q3, Q18, Q19 · Spatial contract | Use the full slide's level-0 frame and distinguish regions, tiles, scales, and stored levels. Per-axis verified calibration avoids treating pyramid indices or objective power as physical measurements. | Coordinate transforms and read windows must be tracked explicitly. Revisit metadata precedence when vendors disagree. The shared frame and calibration requirements hold. |
| Q4–Q6, Q14, Q17 · Models and comparisons | Use transfer learning and independently trainable classification and segmentation branches. Learned multi-scale attention is a required classifier capability. Compare against simpler baselines and preserve task outputs when they disagree. | Joint prediction or suppression of conflicting outputs would hide task-specific behavior. Any decision fusion needs its own validation. Attention improvements remain a hypothesis. |
| Q8, Q16 · Tissue filtering | Measure tumor retention and rejection, reviewed normal tissue retention, verified background removal, total rejection, and workload separately. | Tumor annotations alone cannot verify glass or normal tissue. Select reference regions and acceptance thresholds after inspecting representative slides. |
| Q9 · Execution boundary | Keep the engine independent of Django. Use a local-first demo and portable local CPU, compatible GPU, and temporary AWS GPU execution. | Cloud-only execution limits iteration and permanent services consume budget. Measure full local inference before selecting its execution environment. |
| Q10, Q13, Q17 · Scientific controls | Split before sampling, group by patient where possible, check duplicates, isolate development fixtures from final held-out evaluation, and control ablation variables. | Smaller independent cohorts may reduce statistical power. External or center-held-out evaluation depends on compatible labels, provenance, time, storage, and compute. |
| Q11, Q12 · Results and provenance | Track execution and prediction separately, preserve spatial coverage, and record portable source, configuration, environment, and artifact provenance. | A single success flag or machine-specific output path loses critical information. Choose schemas, failure recovery, and numeric tolerances when operations can be measured. |

## Provisional technical choice

| Decisions | Starting choice and alternative | Revisit when |
| --- | --- | --- |
| Q7, Q19 · Missing calibration | Inspection works without calibration. Calibrated reads require verified spacing. Optional pixel-space debugging must be explicit and excluded from calibrated training/evaluation. A documented external calibration can supply missing spacing. | Inspect vendor metadata and any conflicts on real slides. |
| Q20, Q21 · Paired tiles | Equal configurable output dimensions and a shared center with different physical fields of view. Preserve the target grid, read only the necessary window from the coarsest stored level sufficiently fine on both axes, and resample. Reject requests finer than verified native resolution rather than synthesize detail. | Compare alignment, quality, and cost on representative tissue before selecting dimensions, scales, or resampling methods. |
| Q22 · Annotation masks | Verify source semantics and map geometry to level 0, then rasterize relevant polygons directly onto each output tile with a separate validity mask. Full-resolution slide masks would dominate memory. | Inspect XML groups, holes, exclusions, fill rules, and edge conventions before choosing rasterization details. |
| Q23 · Preview memory | Use pyramid metadata to choose a stored level and enforce a configurable source-pixel limit before decoding, with headroom for intermediate buffers. Unsupported requests return an explicit result. | Add chunked previews only if real fixtures demonstrate a need. Measure peak process RAM on both fixtures. |
| Q15 · Pretraining overlap | Exclude confirmed held-out exposure from the primary independent evaluation and report results separately. With unknown exposure, qualify claims and retain a better-documented baseline. | Investigate licensing, weight availability, training provenance, overlap, and compute before selecting an encoder. Reassess claims when evidence changes. |
| Reading, masks, and manifests | Use OpenSlide regional reads, Pillow/NumPy/OpenCV, simple threshold-based tissue detection, an initially non-overlapping grid, and CSV tile manifests. Coordinate-based reads avoid a large exported tile collection. | Upgrade only if profiling, alignment, or tissue-retention evidence warrants it. |
| Encoder and training baseline | Prioritize ImageNet-pretrained EfficientNet-B4 with a U-Net-style decoder for segmentation. Keep EfficientNet-B0 and ResNet18 for lightweight development and ResNet50 for comparison. Begin classification with frozen pretrained features and basic pooling. Investigate pathology encoders under the Q15 policy. Start with frozen encoders and cached classification embeddings. Selectively fine-tune when evidence justifies it. Use mixed precision, gradient accumulation, and early stopping as appropriate. | Revisit based on validation and measured compute. A lighter baseline may be useful before B4. Choose final checkpoints after controlled comparisons. |

## Experimental hypothesis

| Hypothesis | Comparison and decision evidence |
| --- | --- |
| More context or attention improves slide classification | Progress from single-scale basic pooling to single-scale gated attention MIL, multi-scale fixed feature fusion, learned scale attention with MIL aggregation, and optional local spatial context. Use controlled ablations to isolate multi-resolution training, fixed fusion, scale attention, and region attention. Report failures and cost even when the simpler baseline wins. |
| Multi-resolution segmentation or probability fusion improves localization | Start with single-scale EfficientNet U-Net-style segmentation. Compare BCE, Dice, and combined losses, then test shared training across physical resolutions and multi-scale probability fusion. SAM or MedSAM may be tested for interactive refinement only. |
| Better sampling or stain handling improves generalization | Grow from CAMELYON16 fixtures and consider CAMELYON17 for expanded training or independent evaluation after overlap checks. Establish simple class-balanced supervised sampling before comparing origin, resolution, and tissue stratification or pretrained-feature K-means diversity selection. Compare no normalization, color augmentation, Macenko, and Vahadane on quality, cost and generalization. Test optional normalized spatial coordinates for positional shortcuts. |
| Overlap improves spatial reconstruction | Compare uniform probability averaging with distance-weighted blending on overlapping tiles. Check seam effects, processing cost, and small-lesion retention after thresholding. |
| Selective refinement reduces cost at comparable coverage and sensitivity | Test uncertainty-aware cross-scale attention and targeted high-resolution reads after baseline comparisons. Track explicit coverage and lesion-size-stratified sensitivity so missed small lesions remain visible. |

## Deferred decision

| Open choice | Resolve with |
| --- | --- |
| Final datasets, patient cohorts, slide and patch counts, sampling and clustering parameters, stain references, tissue-reference subset and review procedure | Verified inventories, cohort provenance, representative slides, and training-only pilot comparisons. |
| Final tile size, scale count and resolutions, stride and overlap, interpolation, padding, rounding tolerances, scanner conflict rules, and XML conventions | Real-slide geometry and annotation overlays, boundary tests, and compute measurements. |
| Final encoder, fine-tuning depth, segmentation losses, attention, local context, uncertainty, and optional refinement | Validation ablations, pretraining audit, and resource benchmarks. |
| Tissue and coverage thresholds, criterion for a valid negative, uncertainty handling, recovery, and metric edge cases | Coverage and failure analysis, including empty masks and physical-unit eligibility. |
| Artifact schemas, storage and serialization, cache sizing, memory and runtime targets, and complete local inference | Actual output and resource profiles. Keep portable references and numeric tolerances testable. |
| Supported Python version | Confirm engine dependencies and platform wheels for the active milestone. Reassess PyTorch and GPU compatibility before modeling. |

Planned metrics are ROC-AUC, PR-AUC, F1, sensitivity and specificity for classification; Dice, IoU, precision, recall and HD95 for segmentation; and FROC and lesion-size-stratified sensitivity for lesion detection. Report HD95 in physical units where verified. Assess calibration with ECE, Brier score and reliability diagrams. Report patient, scanner, stain, center and external variation where feasible, alongside latency, throughput, peak RAM/VRAM, parameter counts, processing coverage, GPU hours and cost.
