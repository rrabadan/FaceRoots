# AGENTS.md

Repository guidelines for contributors and coding agents working on **FaceRoots** — an ephemeral, pure-ONNX family facial similarity tool (`auraface_v1` Apache-2.0 default; `buffalo_l` non-commercial optional comparison).

## Repository Layout

- `src/face_roots/`
  - `config.py` — cache paths, `MODEL_SPECS` registry, and thresholds.
  - `types.py` — frozen dataclasses, `CalibrationProfile` schema, and `FaceDetector` / `FaceEmbedder` protocols.
  - `pipeline.py` — ephemeral in-memory orchestrator (`FamilySimilarityPipeline`).
  - `models/` — pure-ONNX SCRFD-10GF detector, 5-point Umeyama alignment, ONNX embedder, and model download registry.
  - `scoring/` — LFW calibration profile I/O, embedding aggregation, z-score, logistic likeness %, and softmax relative split.
- `app/gradio_app.py` — interactive Gradio UI wired to `FamilySimilarityPipeline`.
- `scripts/` — `prefetch_models.py`, `calibrate_lfw.py`, and `eval_families.py`.
- `calibration/` — committed LFW baseline profiles (`auraface_v1.json`, `buffalo_l.json`).
- `docs/` — `architecture.md` and `roadmap.md`.
- `tests/` — offline unit/smoke tests plus `@pytest.mark.integration` ONNX/LFW checks.

## Strict Invariants

- **Pure `onnxruntime` stack**: Zero `insightface` or PyTorch imports. Keep dependencies installable from pre-built wheels without C++/Cython compilation.
- **RGB image contract**: Callers pass `(H, W, 3)` `uint8` RGB NumPy arrays. Convert to BGR internally only when `ModelSpec.input_channel_order == "bgr"`.
- **Ephemeral privacy**: Process user photos strictly in RAM. Never write user images or aligned crops to disk, and never commit personal photos, raw datasets, or `.onnx` weights.
- **Offline-safe imports & UI**: Never download weights or instantiate ONNX sessions at module import time or inside `build_app()`. All non-integration tests must pass offline.
- **Contract & math invariants**:
  - Preserve `FaceDetector`, `FaceEmbedder`, and `CalibrationProfile` compatibility.
  - `relative_share_pct` values always sum to `100.0 ± 1e-6`.
  - `calibrated_likeness_pct` is strictly monotonic in `z_score` and bounded in `(0, 100)`.
  - `sigma_unrel` is floored at `>= 1e-4` to prevent division by zero.

## Verification Commands

```bash
# Lint
uv run ruff check src app scripts tests

# Offline unit and UI smoke tests (no model weights or network required)
uv run pytest -m "not integration"

# Full suite including real ONNX & LFW RGB/BGR sanity checks
uv run pytest
```
