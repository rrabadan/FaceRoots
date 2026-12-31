# FamiliarFaces — Lean PoC Implementation Plan

## Goal Description

Build a lean, ephemeral, server-side **Proof of Concept (PoC)** for **FamiliarFaces**: a computer vision tool where families upload 1–5 face photos per relative (default 2 parents, extensible to $N$ relatives) and 1+ children, and receive:

1. **Calibrated per-relative likeness scores (0–100%)** anchored against an empirical unrelated-face baseline $(\mu_{\text{unrel}}, \sigma_{\text{unrel}})$ computed on LFW.
2. **Relative percentage split** across the selected relatives via temperature-scaled softmax over $z$-scores, paired with explicit **"Balanced / Too close to call"** and **"Low overall resemblance"** badges.
3. **Ephemeral in-memory privacy**: uploaded images are decoded in RAM, embedded via pure CPU `onnxruntime`, and discarded immediately (zero image persistence on disk).

The PoC uses a **pure-ONNX inference pipeline** (SCRFD-10GF detector + 5-point Umeyama alignment + pluggable embedder registry) with **both backbones wired from the start**:

- **`auraface_v1`** *(default)* — `fal/AuraFace-v1` on Hugging Face (`scrfd_10g_bnkps.onnx` + `glintr100.onnx`), **Apache-2.0** commercial-safe license.
- **`buffalo_l`** *(optional comparison)* — InsightFace v0.7 release (`det_10g.onnx` + `w600k_r50.onnx`), **non-commercial research-only** weights.

All higher-complexity features trimmed from the initial `/grill-me` blueprint are preserved in [`docs/roadmap.md`](./roadmap.md).

```mermaid
flowchart LR
    U["Gradio UI (app/gradio_app.py)\n1-5 photos/person in RAM"] --> P["Pipeline (pipeline.py)"]
    P --> D["SCRFD-10GF ONNX Detector\n5-pt landmarks + largest face"]
    D --> A["5-pt Umeyama Align\n112x112 ArcFace crop"]
    A --> E["ONNX Embedder Registry\nauraface_v1 / buffalo_l"]
    E --> M["Unweighted L2 Mean\nper person"]
    M --> S["Calibrated Scorer\nz-score + logistic % + softmax split"]
    C["LFW Baseline JSON\n(calibration/)"] -.-> S
    S --> R["Likeness % + Relative Split\n+ Balanced / Low-Match Badges"]
```

## Key Environment Decision — Pure `onnxruntime` (No `insightface` PyPI Package)

Local environment inspection showed `gcc` and `g++` are not installed on the host, while `uv` already has **Python 3.12.11** cached (16 CPU cores, 60 GB RAM). The `insightface` PyPI package ships a Cython/C++ extension (`face3d`) that fails to build from source without `g++`.

Instead, FamiliarFaces runs both `auraface_v1` and `buffalo_l` ONNX graphs directly via **`onnxruntime` + `opencv-python-headless` + `numpy` + `huggingface-hub`**. Every dependency installs from pre-built `manylinux` wheels with zero C++ compilation and zero PyTorch bloat.

## 1. Project Directory

```text
familarFaces/
├── .gitignore                          # Ignores .venv/, .cache/, data/raw/, __pycache__/, *.onnx
├── .python-version                     # Pins 3.12 for uv
├── pyproject.toml                      # uv project config, pure-wheel dependencies, ruff & pytest
├── uv.lock                             # Locked reproducible dependency graph
├── README.md                           # Quickstart, ephemeral privacy guarantee, licensing notes
├── docs/
│   ├── PLAN.md                         # This approved Lean PoC implementation plan
│   └── roadmap.md                      # Deferred blueprint complexity recorded as next-step jobs
├── .agents/
│   └── agents/                         # Custom subagent role definitions for parallel repo work
│       ├── cv-pipeline-engineer.md     # Owns detector, alignment, ONNX embedder registry
│       ├── metrics-scientist.md        # Owns calibration, scoring math, LFW/local eval scripts
│       ├── ui-app-engineer.md          # Owns Gradio UI, state handling, ephemeral UX
│       └── qa-verifier.md              # Owns pytest suite, privacy & RGB/BGR sanity checks
├── src/
│   └── familiar_faces/
│       ├── __init__.py                 # Public package exports
│       ├── config.py                   # Cache paths, model specs (auraface_v1 + buffalo_l), thresholds
│       ├── types.py                    # Frozen dataclasses & Protocol contracts (Commit #1)
│       ├── models/
│       │   ├── __init__.py
│       │   ├── registry.py             # Model download (HF Hub / GitHub zip) + Embedder registry
│       │   ├── detector.py             # Pure-ONNX SCRFD-10GF detector + basic quality warnings
│       │   ├── align.py                # 5-point Umeyama similarity warp -> 112x112 crop
│       │   └── embedder.py             # Pure-ONNX 512-d ArcFace/AuraFace InferenceSession
│       ├── scoring/
│       │   ├── __init__.py
│       │   ├── calibration.py          # LFW unrelated baseline estimation + JSON load/save
│       │   └── metrics.py              # Mean embedding, cosine, z-score, logistic %, softmax
│       └── pipeline.py                 # Ephemeral in-memory orchestrator: images -> ComparisonResult
├── app/
│   └── gradio_app.py                   # Interactive Gradio 5 PoC UI (model switcher: auraface_v1 / buffalo_l)
├── scripts/
│   ├── prefetch_models.py              # Downloads auraface_v1 and/or buffalo_l into .cache/models/
│   ├── calibrate_lfw.py                # Computes & saves LFW unrelated baseline JSON per model
│   └── eval_families.py                # Evaluates local family folders (+ optional KinFaceW-II)
├── calibration/
│   └── .gitkeep                        # Generated per-model calibration profiles (*.json)
└── tests/
    ├── conftest.py                     # Synthetic image/embedding fixtures & fake detector/embedder
    ├── test_contracts.py               # Milestone 1 skeleton contract & ephemeral smoke tests
    ├── test_align_and_detector.py      # Alignment geometry + warnings (0, >1, <60px face)
    ├── test_scoring_and_calibration.py # z-score math, softmax sum-to-100, Balanced/Low-Match bands
    └── test_gradio_smoke.py            # Headless Gradio handler smoke test
```

## 2. Required Dependencies and Setup Commands

Pure-wheel runtime stack (`pyproject.toml`):
- `onnxruntime>=1.19.0,<2.0.0`
- `opencv-python-headless>=4.10.0`
- `numpy>=1.26.0,<2.3.0`
- `pillow>=10.4.0`
- `huggingface-hub>=0.25.0`
- `scikit-learn>=1.5.0`
- `scipy>=1.14.0`
- `gradio>=5.0.0`
- `pydantic>=2.9.0`

Dev dependencies: `pytest>=8.3.0`, `ruff>=0.7.0`.

```bash
# 1. Pin Python 3.12 and install dependencies
uv python pin 3.12
uv sync

# 2. Verify Milestone 1 skeleton offline (no model weights required)
uv run ruff check src app scripts tests
uv run pytest -m "not integration"

# 3. Prefetch ONNX weights into .cache/models/
uv run python scripts/prefetch_models.py --model all

# 4. Generate LFW unrelated-pair calibration baselines
uv run python scripts/calibrate_lfw.py --model auraface_v1 --num-pairs 1000
uv run python scripts/calibrate_lfw.py --model buffalo_l --num-pairs 1000

# 5. Run full test suite including ONNX integration checks
uv run pytest

# 6. Launch Gradio PoC locally
uv run python app/gradio_app.py

# 7. Evaluate on local family folders (or optional KinFaceW-II directory)
uv run python scripts/eval_families.py --families-dir data/eval_families --model auraface_v1
```

## 3. Milestone 1 Skeleton (Commit #1) & Parallel Workstreams

**Commit #1 (`chore: bootstrap PoC skeleton and frozen core contracts`)** freezes every cross-module data structure, `Protocol` interface, config schema, custom subagent role definition, roadmap doc, and fake-backend smoke test before parallel feature work starts.

### Parallel Feature Workstreams Unlocked After Commit #1

| Workstream | Owner Role | Exclusive Files | Can Start After Commit #1? |
| :--- | :--- | :--- | :--- |
| **WS-1: Pure-ONNX CV Pipeline** | `cv-pipeline-engineer` | `src/familiar_faces/models/*`, `scripts/prefetch_models.py`, `tests/test_align_and_detector.py` | Yes |
| **WS-2: Calibration & Eval Harness** | `metrics-scientist` | `src/familiar_faces/scoring/*`, `scripts/calibrate_lfw.py`, `scripts/eval_families.py`, `calibration/*.json`, `tests/test_scoring_and_calibration.py` | Yes |
| **WS-3: Gradio PoC UI** | `ui-app-engineer` | `app/gradio_app.py`, `tests/test_gradio_smoke.py` | Yes |
| **WS-4: Integration & QA** | `qa-verifier` | `tests/conftest.py`, `tests/test_contracts.py`, `tests/test_integration.py`, `README.md` | Runs continuously & signs off final merge |

## 4. Custom Subagent Roles (`.agents/agents/`)

1. **`cv-pipeline-engineer.md`** — Pure-ONNX SCRFD-10GF decoding, 5-point Umeyama alignment, `auraface_v1` & `buffalo_l` ONNX embedders, and model prefetch/registry. Zero `insightface`/PyTorch imports; strict RGB contract.
2. **`metrics-scientist.md`** — Multi-photo L2 centroid math, z-score standardization, logistic likeness %, softmax relative split, `"Balanced"` / `"Low overall resemblance"` bands, LFW calibration, and local family / optional KinFaceW-II evaluation.
3. **`ui-app-engineer.md`** — Gradio 5 ephemeral UI, 1–5 photos/person, N relatives + 1+ children, aligned 112×112 face previews, calibrated bars + relative split + warning badges, and model switcher (`auraface_v1` / `buffalo_l`).
4. **`qa-verifier.md`** — Contract enforcement on `types.py`, zero-disk-write privacy audit, end-to-end integration tests with real ONNX weights, and LFW RGB/BGR sanity checks (`same-person mean cosine > 0.50` vs. `unrelated ~ 0.00 ± 0.10`).

## 5. Verification Plan

### Automated Checks
- `uv run ruff check src app scripts tests`
- `uv run pytest -m "not integration"` (Milestone 1 & unit tests, offline)
- `uv run pytest -m integration` (after WS-1/WS-2 download weights & calibrate LFW)

### Expected Sanity Invariants
- **RGB/BGR sanity check**: Same-person LFW pairs achieve mean cosine `> 0.50` while unrelated LFW pairs sit near `0.00 ± 0.10`.
- **Math invariants**: Relative shares sum to `100.0% ± 1e-6`, identical parent embeddings set `is_balanced == True`, near-baseline similarities set `is_low_overall_match == True`.
- **Privacy check**: `FamilySimilarityPipeline.compare(...)` writes zero image files to disk.

### Manual Verification (Post-Milestone 2)
1. Launch `uv run python app/gradio_app.py`.
2. Upload 1–3 photos for Parent A, Parent B, and Child; confirm aligned face crop previews, calibrated 0–100% scores, relative split, and switching between `auraface_v1` and `buffalo_l`.
3. Verify non-face photos surface clean warnings without tracebacks and multi-face photos warn `multiple_faces` while previewing the largest selected face.

## 6. Deferred Blueprint Complexity

See [`docs/roadmap.md`](./roadmap.md) for all six deferred next-step jobs (**JOB-01** through **JOB-06**) preserved from the full `/grill-me` blueprint.
