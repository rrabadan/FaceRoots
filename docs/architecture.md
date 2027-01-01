# FaceRoots — Architecture

## Overview

**FaceRoots** is an ephemeral, server-side computer vision tool that compares 1+ people (subjects) against 2+ relatives (parents, grandparents, siblings, aunts/uncles; extensible to $N$ relatives) using 1–5 face photos per person and outputs:

1. **Calibrated per-relative likeness scores (0–100%)** anchored against an empirical unrelated-face baseline $(\mu_{\text{unrel}}, \sigma_{\text{unrel}})$ computed on LFW.
2. **Relative percentage split** across the selected relatives via temperature-scaled softmax over $z$-scores, paired with explicit **"Balanced / Too close to call"** and **"Low overall resemblance"** badges.
3. **Ephemeral privacy**: the core pipeline processes images strictly in RAM via pure CPU `onnxruntime` and discards arrays immediately. The Gradio web UI routes temporary uploads to RAM-backed storage (`/dev/shm` when available), deletes uploaded files after each run (with a 60s `delete_cache` backstop), and renders aligned crops inline as base64 PNGs. When hosted remotely, photos are processed ephemerally on the server CPU.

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

## Pure-ONNX Runtime Architecture

The `insightface` PyPI package ships a Cython/C++ extension (`face3d`) that requires a local C++ compiler toolchain. To keep installation simple, portable, and lightweight, FaceRoots runs ONNX graphs directly via **`onnxruntime` + `opencv-python-headless` + `numpy` + `huggingface-hub`**.

- Every dependency installs from pre-built `manylinux` wheels with zero C++/Cython compilation and zero PyTorch bloat.
- Both inference backbones are wired through a pluggable registry behind `FaceDetector` and `FaceEmbedder` protocols:
  - **`auraface_v1`** *(default)* — `fal/AuraFace-v1` on Hugging Face (`scrfd_10g_bnkps.onnx` + `glintr100.onnx`), **Apache-2.0** commercial-safe license.
  - **`buffalo_l`** *(optional comparison)* — InsightFace v0.7 release (`det_10g.onnx` + `w600k_r50.onnx`), **non-commercial research-only** weights.

## Project Structure

```text
FaceRoots/
├── .gitignore                          # Ignores .venv/, .cache/, data/raw/, __pycache__/, *.onnx
├── .python-version                     # Pins Python 3.12 for uv
├── pyproject.toml                      # uv project config, pure-wheel dependencies, ruff & pytest
├── requirements.txt                    # Pure-wheel runtime dependencies for Hugging Face Spaces
├── uv.lock                             # Locked reproducible dependency graph
├── README.md                           # Quickstart, ephemeral privacy guarantee, licensing notes
├── docs/
│   ├── architecture.md                 # System architecture, ONNX pipeline, and invariants
│   └── roadmap.md                      # Planned next-step milestones and research jobs
├── src/
│   └── face_roots/
│       ├── __init__.py                 # Public package exports
│       ├── config.py                   # Cache paths, model specs (auraface_v1 + buffalo_l), thresholds
│       ├── types.py                    # Frozen dataclasses & Protocol contracts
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
│   ├── gradio_app.py                   # Interactive Gradio UI (model switcher: auraface_v1 / buffalo_l)
│   └── hf_space.py                     # Hugging Face Space entrypoint (auraface_v1-only + notice)
├── scripts/
│   ├── prefetch_models.py              # Downloads auraface_v1 and/or buffalo_l into .cache/models/
│   ├── calibrate_lfw.py                # Computes & saves LFW unrelated baseline JSON per model
│   └── eval_families.py                # Evaluates local family folders (+ optional KinFaceW-II)
├── calibration/
│   ├── auraface_v1.json                # Empirical LFW calibration profile (auraface_v1)
│   └── buffalo_l.json                  # Empirical LFW calibration profile (buffalo_l)
└── tests/
    ├── conftest.py                     # Synthetic image/embedding fixtures & fake detector/embedder
    ├── test_contracts.py               # Core contract, warning, and ephemeral privacy tests
    ├── test_align_and_detector.py      # Alignment geometry, SCRFD decoding, NMS, and registry tests
    ├── test_scoring_and_calibration.py # z-score math, softmax sum-to-100, calibration & eval tests
    ├── test_gradio_smoke.py            # Offline Gradio handler & UI wiring smoke tests
    └── test_integration.py             # Real ONNX inference, LFW RGB/BGR sanity, and privacy tests
```

## Verification & Sanity Invariants

### Automated Checks

```bash
# Lint and offline unit tests (no model weights or network required)
uv run ruff check src app scripts tests
uv run pytest -m "not integration"

# Integration checks (requires prefetched ONNX weights and LFW data)
uv run pytest -m integration
```

### Expected Sanity Invariants

- **RGB/BGR sanity check**: Same-person LFW pairs achieve mean cosine `> 0.50` while unrelated LFW pairs sit near `0.00 ± 0.10`.
- **Math invariants**: Relative shares sum to `100.0% ± 1e-6`, calibrated likeness is strictly monotonic in $z$-score and bounded in $(0, 100)$, identical relative embeddings set `is_balanced == True`, and near-baseline similarities set `is_low_overall_match == True`.
- **Privacy invariant**: `FamilySimilarityPipeline.compare(...)` and `compare_many(...)` write zero image files to disk.

### Manual Smoke Check

1. Launch `uv run python app/gradio_app.py`.
2. Upload 1–3 photos for **Person to Compare** and 2+ **Relatives** (e.g., parents, grandparents, siblings, aunts/uncles); confirm aligned `112×112` face crop previews, calibrated 0–100% scores, relative split, and switching between `auraface_v1` and `buffalo_l`.
3. Verify non-face photos surface clean warnings without tracebacks and multi-face photos warn `multiple_faces` while previewing the largest selected face.

## Planned Next Steps

See [`docs/roadmap.md`](./roadmap.md) for the prioritized next-step jobs (**JOB-01** through **JOB-06**).
