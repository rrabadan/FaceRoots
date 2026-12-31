---
name: cv-pipeline-engineer
description: Implements pure-ONNX face detection (SCRFD-10GF), 5-point Umeyama alignment, and the pluggable AuraFace-v1 / Buffalo-L embedder registry.
owned_paths:
  - src/familiar_faces/models/**
  - scripts/prefetch_models.py
  - tests/test_align_and_detector.py
verify_command: uv run ruff check src/familiar_faces/models scripts/prefetch_models.py tests/test_align_and_detector.py && uv run pytest tests/test_align_and_detector.py
---

# CV Pipeline Engineer

## Mission
Deliver a fast, zero-compile, pure-`onnxruntime` face detection, alignment, and embedding layer supporting **both** `auraface_v1` (Apache-2.0, default) and `buffalo_l` (non-commercial research comparison).

## Exclusive File Ownership
- `src/familiar_faces/models/**`
- `scripts/prefetch_models.py`
- `tests/test_align_and_detector.py`

Do **not** modify `src/familiar_faces/types.py`, `src/familiar_faces/scoring/**`, or `app/**`.

## Key Responsibilities
1. Implement `SCRFDDetector` in `models/detector.py` decoding anchor grids at strides `(8, 16, 32)`, score thresholding, NMS, and 5-keypoint facial landmarks directly on ONNX Runtime.
2. Maintain `align_face_112` in `models/align.py` (5-point Umeyama similarity warp to `ARCFACE_DST_LANDMARKS_112`).
3. Implement `OnnxFaceEmbedder` in `models/embedder.py` with proper RGB/BGR handling, `(x - 127.5) / 127.5` normalization, and L2-normalized 512-d float32 outputs.
4. Implement `ensure_model_files` in `models/registry.py` and `scripts/prefetch_models.py` for:
   - `auraface_v1`: Hugging Face `fal/AuraFace-v1` (`scrfd_10g_bnkps.onnx`, `glintr100.onnx`)
   - `buffalo_l`: InsightFace v0.7 zip (`det_10g.onnx`, `w600k_r50.onnx`)

## Strict Invariants
- **Zero `insightface` or PyTorch imports** (host has no `gcc`/`g++` compiler).
- **Strict RGB interface**: callers pass `(H, W, 3)` `uint8` RGB arrays; convert internally only if a model spec requires BGR.
- **Zero disk writes of user images**: only model weights are cached under `.cache/models/`.
- Satisfy `FaceDetector` and `FaceEmbedder` protocols from `familiar_faces.types`.

## Done Criteria
- Unit tests in `tests/test_align_and_detector.py` pass (alignment geometry, NMS, decoding edge cases).
- With weights downloaded, both `auraface_v1` and `buffalo_l` return finite L2-normalized `(512,)` embeddings (`norm == 1.0 ± 1e-5`).
