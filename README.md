# MutaSight

MutaSight is a final-year digital pathology research project. It aims to analyze gigapixel whole-slide images of lymph node tissue with bounded memory, classify slides for breast cancer metastasis, segment tumor tissue, and locate candidate lesions. The planned local viewer displays spatially aligned tumor probabilities and separate attention maps. See [CONTEXT.md](CONTEXT.md) for clinical scope and requirements.

## System overview

The planned Python engine reads slide pyramids and produces spatially aligned tiles. Independent classification and segmentation branches use pretrained encoders. Classification uses learned multi-scale attention, while spatial reconstruction combines segmentation predictions into maps and candidate lesions. A local Django backend and React viewer will consume portable analysis artifacts. See [architecture](docs/architecture.md) for component boundaries and which parts are implemented.

| Area | Stack |
| --- | --- |
| Image processing | Python, OpenSlide, OpenCV, NumPy, Pillow |
| Modeling and evaluation | PyTorch, Torchvision, Albumentations, scikit-learn |
| Application | Django, React, TypeScript, Vite, OpenSeadragon |
| Benchmark-dependent native work | C++, pybind11, CMake |
| Temporary cloud execution | AWS EC2 and S3 |

## Repository and status

| Location | Current state |
| --- | --- |
| [client/](client/) | React/TypeScript starter with locked npm dependencies. |
| `engine/` | Planned location of the standalone WSI engine. The working directory is empty. |
| [server/](server/) | Placeholder for the planned Django backend. |
| `requirements.txt` | Provisional Python dependency list in the working tree. |
| [docs/](docs/) | [Architecture](docs/architecture.md), [decisions](docs/decisions.md), and [roadmap](docs/roadmap.md). |
| [AGENTS.md](AGENTS.md) | Coding agent instructions. |

The CPU slide inspector (`python engine/inspect_slide.py SLIDE`, shared helpers in `engine/wsi.py`, output in `data/inspection/`; dev tools: `pip install pytest ruff tifffile` in `venv/`) is implemented and verified on both fixtures, pending review. Run the unit tests with `pytest` and the real-slide checks with `pytest -m real_slide -s`. See the [acceptance criteria](docs/roadmap.md#1-wsi-inspection).

## Development setup

The commands below run the existing frontend starter and check that the local WSI reader dependencies import.

**Frontend starter** · Verified with Node.js 24 and npm 11. From the repository root:

```sh
cd client
npm ci
npm run lint
npm run build
npm run dev -- --host 127.0.0.1
```

Open the loopback URL printed by Vite. Lint and build passed, and the dev server served the starter over HTTP in a temporary copy of the client.

**Python reader check** · From the repository root, create a local environment with uv and an installed Python 3.14 interpreter if `venv/` is absent. This installs only the reader dependencies.

```sh
uv venv --python 3.14 --no-python-downloads venv
uv pip install --python venv/bin/python openslide-python openslide-bin Pillow
```

Check either the new environment or the existing `venv/`.

```sh
./venv/bin/python -c 'import openslide, PIL; print(openslide.__version__, openslide.__library_version__, PIL.__version__)'
```

Setup and imports passed in a fresh Linux environment using Python 3.14.10, OpenSlide Python 1.4.7, native OpenSlide 4.0.1, and Pillow 13.0.0. The repository has no Python application entry point or test suite yet.

## Engineering conventions

- **Python dependencies and compatibility.** When Python implementation starts, use the project's `venv/` with a root `pyproject.toml` for direct dependencies, compatible Python versions, and development tools. No lock file for now. Keep development tools separate from runtime dependencies and introduce heavier packages when their milestone needs them. Confirm wheel and native-library compatibility on the intended platforms before setting the supported Python range. The current reader import check establishes local compatibility only. Recheck PyTorch and GPU support at the modeling milestone.
- **Code and tests.** Configure Ruff for linting and formatting and use type annotations on functions and data boundaries. Use Pytest for focused behavior checks. Unit tests cover pure geometry and validation, synthetic fixtures exercise deterministic pixel and boundary cases, and integration tests exercise the command and artifact path. Run real-slide checks separately against local fixtures and record which slides, commands, and measurements were used.
- **Git and data.** Use small, reviewable milestone commits with relevant tests and documentation. Keep raw slides, downloaded annotations, generated datasets, checkpoints, caches, and large artifacts outside Git. Version code, small reproducible experiment configurations, and split manifests with portable dataset identifiers and references.
- **Experiments and benchmarks.** Record each experiment's code version, config, split version, seeds, checkpoint, metrics, and hardware using the [provenance contract](CONTEXT.md#execution-reliability-and-portability). Version checkpoints and artifact sets under their run identities. Record representative workloads, timings, coverage, throughput, RAM/VRAM, and GPU hours. Use simple local records until a concrete need justifies a tracking service.
- **Secrets and AWS.** Supply credentials through local environment configuration or the cloud credential mechanism. Keep secrets outside version control, example values free of secrets, and credentials out of logs and artifacts. For each AWS run, record the estimated and actual compute, storage, and transfer costs and remaining credits against the USD 200 budget. Check quota and available credits before launch and shut down temporary instances when work finishes.
- **Research attribution.** Cite original papers, official dataset and model sources, and applicable licenses. Record the source and version actually used. Attribute borrowed code or methods and distinguish published numbers from local results.
