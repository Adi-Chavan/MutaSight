# Architecture

The implemented parts are a React/Vite starter and the first stages of the standalone engine (slide inspection, annotation handling, tissue detection and multi-scale tiling, described in the [engine guide](engine-guide.md)). The model pipelines, the Django application, the viewer, and the cloud workflow are proposed. [CONTEXT.md](../CONTEXT.md) defines the domain contracts, [decisions.md](decisions.md) records choices and experiments, and [roadmap.md](roadmap.md) governs implementation order.

## Proposed analysis flow

```mermaid
flowchart LR
    Slide["Local WSI or staged S3 object"] --> Prep["Python WSI reader and preprocessing"]
    Prep --> Tiles["Aligned tile stream and region manifest"]
    Tiles --> Classify["Encoder features and slide classification"]
    Tiles --> Segment["Segmentation tile probabilities"]
    Segment --> Reconstruct["Spatial reconstruction and candidate lesions"]
    Classify --> Results["Portable results, coverage and provenance"]
    Reconstruct --> Results
    Results --> Django["Local Django backend"]
    Django --> Client["React and OpenSeadragon viewer"]
```

## WSI engine and data preparation

The Python engine owns slide inspection, coordinate transformations, tissue detection, tiling, and annotation mapping. OpenSlide reads pyramid metadata and bounded image regions. Pillow, NumPy, and OpenCV handle image buffers and transformations. The inspection CLI is the first interface. It outputs slide metadata and a preview with its level-0 transform. It runs independently of the web app.

Dataset preparation associates slide identities, annotations, patient groups, and split manifests before generating training samples. Tissue filtering and aligned tiles use one spatial convention. The provisional approach maps verified annotation geometry into level 0 and rasterizes only the tile being supervised. Validity records distinguish usable ground truth from unlabeled and padded regions. Training and evaluation share transform logic. Inference has no dependency on annotations.

## Training and inference

- **Classification** extracts pretrained features grouped by spatial region and scale into a slide bag. Frozen embeddings can be cached under the source, preprocessing, region, scale, and encoder checkpoint identity. The classifier evolves from simple pooling to learned scale and region attention following the [controlled experiments](decisions.md#experimental-hypothesis).
- **Segmentation** has its own training and inference path. An encoder and U-Net-style decoder are the starting candidate. The branch predicts pixel probabilities and can run on single-scale tiles while classification uses several scales. Train against valid supervision and evaluate independently of slide classification.
- **Reconstruction** projects tile probabilities into a shared level-0 frame without allocating a full-resolution gigapixel array. Combine overlapping probabilities before thresholding, retain coverage and weak signals, and derive candidate lesions from the reconstructed outputs. Store attention and optional uncertainty as separate explanations. The result preserves each task's outcome and any disagreement.

## Storage and artifact management

Keep source slides, downloaded annotations, caches, checkpoints, and large generated outputs outside Git. Start with local storage. S3 can stage data and retain experiment artifacts between temporary AWS runs. Relocatable references connect versioned split manifests, model checkpoints, and analysis outputs. The [provenance contract](../CONTEXT.md#execution-reliability-and-portability) defines what must travel with them. Choose spatial storage, cache layout, and output formats after measuring actual artifact sizes and access patterns.

## Application and execution

Django will coordinate a single analysis and expose saved results and status to a local React/TypeScript dashboard. OpenSeadragon will display zoomable slides and level-0-aligned overlays. Public dataset imports and viewing saved results define the initial application scope. Keep UI concerns out of the engine, which can run offline on CPU, on a compatible local GPU, or on temporary AWS EC2 GPU instances using portable inputs and outputs.

Python remains the pipeline and orchestration layer. If profiling identifies a meaningful bottleneck, keep any C++ implementation behind a narrow pybind11 boundary and build it with CMake. Test equivalence against the Python behavior and measure the speed and memory effect before adopting it.
