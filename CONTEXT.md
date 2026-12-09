# MutaSight

MutaSight is a final-year digital pathology research prototype. Its locked prediction scope is binary whole-slide classification of metastatic breast cancer present or absent in lymph node tissue, tumor segmentation, candidate lesion localization, spatial tumor probabilities, and attention-based visualization. Broader cancer types and tumor subtypes are outside the initial scope. The image-processing and ML pipeline is the core deliverable. The final viewer displays a research-use notice.

The provisional research direction is **resource-efficient, uncertainty-aware multi-scale whole-slide metastasis analysis with explicit processing coverage and interpretable lesion localization**. Investigate predictive quality, small-lesion sensitivity, calibration, compute, and memory trade-offs. Learned multi-scale attention is mandatory for final classification. Improved accuracy and benefits from uncertainty-guided refinement are experimental hypotheses. Combining established methods alone does not establish novelty. Published performance figures do not guarantee project results.

The requirements below consolidate the closed review of Q1–Q24. See the [decision record](docs/decisions.md) for rationale, provisional policies, and experiments, the [architecture](docs/architecture.md) for component boundaries, and the [roadmap](docs/roadmap.md) for the active milestone.

## Agreed terminology

| Term | Meaning |
| --- | --- |
| Slide | The original whole-slide image (WSI). |
| Region | A spatial location anchored in the slide's level-0 coordinate system. |
| Tile | An image sampled from a region at a specific resolution and spatial footprint. |
| Scale | Physical sampling resolution, preferably expressed in microns per pixel when calibration is available. |
| Pyramid level | A stored resolution level of the original slide. Its physical resolution depends on calibration and downsampling. |
| Multi-resolution training | Training using samples at multiple physical resolutions. |
| Fixed feature fusion | Combining features from different scales using a predetermined rule. |
| Learned scale attention | Learned weighting of information from different scales. |
| Region attention | Learned weighting of spatial instances within a slide bag. |
| Slide bag | The collection of spatial tile instances used for slide-level classification. |
| Valid supervision | The area with known, usable ground-truth labels. |
| Processing coverage | The spatial accounting of processed, rejected, skipped, and failed areas or regions. |
| Execution status | The progress or completion condition of an analysis, independent of its prediction. |
| Prediction outcome | A positive, negative, or unavailable result for a prediction task. |

Multiple tiles at different scales can belong to one region and share the same physical center. Keep scale attention, region attention, and spatial tumor probabilities distinct.

## Locked requirements

### Spatial geometry and calibration

- Use the full slide's level-0 reference frame, upper-left origin, X rightward, Y downward, and half-open rectangular footprints. Distinguish pixel centers from boundaries. Preserve floating-point geometry until an operation needs integer coordinates. Document and test rounding, axis ordering, boundary handling, and coordinate round trips.
- Cropped previews, tiles, masks, and heatmaps retain their transformations to level 0. Distinguish requested output footprints from actual integer-aligned source read windows. Pyramid downsampling factors may be noninteger and need not be powers of two.
- Preserve independent X/Y physical pixel spacing and calculate each axis independently. Inspection and previews work with missing, invalid, or conflicting calibration. Physically calibrated extraction requires verified calibration. External calibration records its source and provenance. Nominal scanner magnification alone cannot establish pixel spacing.
- Keep raw slides read-only and processing memory-bounded. Track valid pixels and coverage. Preserve cross-scale region pairing through preprocessing, feature extraction, caching, training, and inference.

### Data integrity and scientific validity

- Initial development fixtures are one annotated tumor CAMELYON16 pyramidal TIFF with its matching annotation and one confirmed normal CAMELYON16 TIFF. Verify dataset source, slide identity, annotation pairing, and file sizes before acquisition. Download only selected files. These fixtures establish functionality, and final training/evaluation datasets remain undecided. Use appropriately licensed public data.
- Split before generating training samples. Keep all tiles and magnifications of a slide in one split and group by patient wherever reliable IDs exist. Check duplicates, document provenance limitations, and maintain reproducible, versioned split manifests.
- Exclude development fixtures, their derivatives, and known same-patient slides from final held-out evaluation. They may support development or training. Use validation for model selection, threshold tuning, and architectural decisions. Final test data stays untouched until final evaluation.
- Verify annotation coordinate frame, units, semantics, and completeness before treating annotations as ground truth. Preserve valid supervision separately from tumor labels. Unannotated pixels have unknown tissue/background and tumor-label status unless independently established. Confirmed normal slides may provide negative tumor supervision within valid tissue.
- Validate tissue filtering with independent measurements of annotated tumor retention/rejection, normal tissue retention on manually reviewed references, verified background removal, total rejected area/regions, and workload reduction. Visually inspect rejected tumor regions. Tumor annotations alone cannot establish complete tissue ground truth.
- Annotation-guided sampling is allowed for supervised training. Normal inference operates independently of ground-truth annotations. Fit clustering, stain references, and other learned preprocessing exclusively on training data. Preserve representative spatial slide bags for MIL instead of applying segmentation class balancing indiscriminately.
- Evaluate on untouched slides from distinct patient groups where identifiable. Examine scanner, staining, and center variation where metadata supports it. External or center-held-out evaluation depends on data provenance, compatible labels/annotations, storage, compute budget, and time. Qualify generalization claims to match the evidence.

### Model behavior, outputs, and evaluation

- Use pretrained encoders and transfer learning. Maintain independently trainable and testable classification and segmentation branches. Segmentation may begin single-scale. Whether it benefits from multi-scale features remains experimental.
- Implement and evaluate learned multi-scale attention for classification. Retain single-scale and simple multi-scale fusion baselines. Attention may perform worse, in which case report the comparison and failure analysis.
- Control splits, reference region locations, tissue filtering, evaluation procedures, and training/model-selection protocols. Control encoder architecture and initialization where applicable. Additional physical context across scales is intentional. Document unavoidable differences. Use ablations to isolate encoder, sampling, stain, multi-scale context, attention, and spatial-context effects.
- Preserve classification, segmentation, and lesion outputs and their scores independently. Flag disagreement in results and dashboard. Preserve a negative classification alongside any segmentation-derived candidate lesion. Evaluate each task against its own ground truth. Model disagreement is independent of execution failure. Any future decision fusion requires separate validation.
- Keep distinct artifacts for slide classification probability, raw spatial tumor probability maps, binary segmentation masks, candidate lesion locations, attention maps, uncertainty maps when available, processing coverage, execution status, and provenance. Attention weights must never be presented as tumor probabilities. Keep weak probability signals available for failure analysis. Reconstruct probability maps before thresholding and validate post-processing for small-lesion retention.
- Evaluate classification, segmentation, lesion sensitivity, generalization, and systems cost. Report parameters, coverage, GPU hours, latency, and memory alongside predictive quality. Select thresholds on validation data. See the [decision record](docs/decisions.md#deferred-decision) for open metric protocols.

### Execution, reliability, and portability

- The engine executes independently of Django. Support local CPU development and small-scale verification, compatible local GPUs, and temporary AWS GPU execution for expensive training, feature extraction, and inference. Measure whether complete local inference is practical.
- The local-first demo uses Django and React, imports supported public dataset slides, inspects saved results, and processes one analysis at a time. Keep the engine free of Django dependencies. Production-scale uploads, distributed orchestration, permanent cloud infrastructure, and automatic GPU provisioning are outside the current scope.
- Conceptually distinguish pending, processing, completed, incomplete, failed, and insufficient analyzable tissue. Track positive, negative, and unavailable prediction outcomes independently. Zero accepted tiles, corrupted regions, interruption, or inadequate coverage must produce explicit outcomes. A valid negative requires successful processing under the accepted coverage policy. Preserve processed, rejected, skipped, and failed coverage. Label retained incomplete/debug artifacts explicitly.
- Each analysis and training experiment records source slide identities and checksums, dataset/split version, preprocessing config, coordinate conventions and calibration, model architecture/checkpoint identity, pretrained encoder identity/version, software and relevant hardware, applicable seeds, coverage, artifact references, applicable evaluation thresholds, and source code version. Calculate checksums with streaming reads.
- Models and artifacts remain usable across local machines, AWS instances, and persistent storage. Use relocatable manifest references. Establish operation-specific CPU/GPU numerical tolerances through testing.
