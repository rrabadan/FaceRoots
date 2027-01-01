---
title: FaceRoots
emoji: 🌿
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app/hf_space.py
license: apache-2.0
pinned: false
short_description: Who do you look like most? Compare faces with relatives!
tags:
  - face-recognition
  - image-analysis
  - computer-vision
  - onnx
---

# FaceRoots

[![Live Demo on Hugging Face Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-md.svg)](https://huggingface.co/spaces/irabadan/FaceRoots)

Ephemeral computer-vision app that compares 1+ people (subjects) against 2+ relatives (parents, grandparents, siblings, aunts/uncles, etc.) using 1–5 face photos per person and outputs:

1. **Calibrated per-relative likeness (0–100%)** anchored against an empirical LFW unrelated-face baseline.
2. **Relative percentage split** across selected relatives (temperature-scaled softmax over z-scores), with **"Balanced / Too close to call"** and **"Low overall resemblance"** badges.

## Privacy Guarantee

The core `FamilySimilarityPipeline` decodes and processes images **strictly in memory (RAM)** as `uint8` NumPy RGB arrays and never writes user photos or aligned crops to disk.

In the **Gradio web UI**, temporary uploads are routed to RAM-backed storage (`/dev/shm` when available), deleted immediately after each comparison (with a ~1–2 minute `delete_cache` backstop for unsubmitted uploads), and aligned face crops are rendered inline as base64 PNG data URIs rather than saved to cache files. Because Gradio deduplicates identical uploads by content hash, single-user or low-concurrency use is the intended mode. If an operator explicitly sets `GRADIO_TEMP_DIR`, that directory is respected as-is and the operator owns its storage backing and permissions. When hosted remotely, uploaded photos are sent to that server for ephemeral CPU processing.

## Model Registry & Licensing

FaceRoots runs pure **`onnxruntime`** (no `insightface` C++ build, no PyTorch) with two wired backbones:

| Model ID | Source | License | Default? |
| :--- | :--- | :--- | :--- |
| `auraface_v1` | `fal/AuraFace-v1` (Hugging Face) | **Apache-2.0** (commercial-safe) | Yes |
| `buffalo_l` | InsightFace v0.7 release (`buffalo_l.zip`) | Non-commercial research only | Optional comparison |

## Quickstart

Requires `uv` (Python 3.12 is pinned via `.python-version`).

```bash
# Install pure-wheel dependencies
uv sync

# Run offline checks (no model weights or network required)
uv run ruff check src app scripts tests
uv run pytest -m "not integration"
```

### Prefetch Weights, Calibrate & Run Full Checks

```bash
# Prefetch both ONNX model packs into .cache/models/
uv run python scripts/prefetch_models.py --model all

# Generate LFW unrelated-pair calibration baselines in calibration/
uv run python scripts/calibrate_lfw.py --model auraface_v1 --num-pairs 1000
uv run python scripts/calibrate_lfw.py --model buffalo_l --num-pairs 1000

# Run full suite including real ONNX & RGB/BGR sanity integration checks
uv run pytest
```

## Gradio Web UI

Launch the interactive local web UI:

```bash
uv run python app/gradio_app.py
```

Key capabilities:
- **Model switcher** (`auraface_v1` Apache-2.0 default vs. `buffalo_l` non-commercial research) with live license notice.
- **Ephemeral processing** with RAM-backed Gradio temp storage (`/dev/shm`), immediate post-run upload deletion, inline base64 crops, and an explicit privacy notice.
- **1–5 photos per person** with editable defaults (**Person to Compare**, **Relative 1**, **Relative 2**, plus **`+ Add Person`** / **`+ Add Relative`** for extra subjects and relatives such as parents, grandparents, siblings, aunts, or uncles) via `compare_many`.
- **Transparency note** reminding users that scores reflect visual similarity and can be influenced by age and gender similarity.
- **Interpretable outputs**: winner / **Balanced / Too close to call** / **Low overall resemblance** badges, calibrated 0–100% likeness scores, relative percentage split, aligned `112×112` face crop gallery thumbnails, quality warning banners (`no_face`, `multiple_faces`, `small_face`), and a collapsible **Advanced / Debug** accordion showing raw cosine similarity, z-scores, photo counts, and active calibration stats.

## Hugging Face Space Deployment

Live public demo: **[huggingface.co/spaces/irabadan/FaceRoots](https://huggingface.co/spaces/irabadan/FaceRoots)**

FaceRoots is deployed as a ZeroGPU Gradio Space (ONNX Runtime with CUDA/CPU fallback) using:
- **Entrypoint**: [`app/hf_space.py`](app/hf_space.py) (configured via `app_file` in the YAML frontmatter above; avoids shadowing the `app/` package).
- **Dependencies**: [`requirements.txt`](requirements.txt) (pure-wheel runtime dependencies only — zero PyTorch, zero `insightface`).
- **Model restriction**: Hosted Space runs Apache-2.0 **`auraface_v1`** only (`buffalo_l` stays available for local non-commercial comparison). Weights are prefetched at container startup in `main()`, while imports and `build_app()` remain offline-safe.
- **Privacy banner**: A single banner explains ephemeral `/dev/shm` temp storage, immediate post-run upload deletion, inline base64 crops, and optional local execution (`uv run python app/gradio_app.py`) for maximum privacy with personal photos.

## Local Family & KinFaceW-II Evaluation

Evaluate local family folders or an optional KinFaceW-II directory using `scripts/eval_families.py`:

```bash
# Local family folder evaluation (default subject prefixes: subject, child)
uv run python scripts/eval_families.py --families-dir data/eval_families --model auraface_v1

# Override which folder prefixes identify subjects (repeatable or comma-separated)
uv run python scripts/eval_families.py --families-dir data/eval_families --subject-prefix target

# Optional KinFaceW-II kinship benchmark (F-S / F-D / M-S / M-D breakdown)
uv run python scripts/eval_families.py --kinfacew-dir data/KinFaceW-II --model auraface_v1
```

Expected `--families-dir` folder layout:

```text
data/eval_families/
└── family_01/
    ├── parent_a/
    │   ├── img1.jpg
    │   └── img2.png
    ├── parent_b/
    │   └── img1.jpg
    ├── grandparent/      # Any folder not matching --subject-prefix is treated as a relative
    │   └── img1.webp
    └── subject_1/        # Folders starting with "subject" or "child" (default) are evaluated as subjects
        └── img1.jpg
```

Supported image extensions: `.jpg`, `.jpeg`, `.png`, `.webp`. Never commit personal family photos, raw datasets, or `.onnx` weights to git.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — System architecture, pure-ONNX pipeline design, and verification invariants.
- [`docs/roadmap.md`](docs/roadmap.md) — Planned next-step milestones and research jobs.
