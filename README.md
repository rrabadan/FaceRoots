# FamiliarFaces

Ephemeral computer-vision Proof of Concept (PoC) that compares 1–5 face photos per relative (default 2 parents, extensible to grandparents/aunts/uncles) against 1+ children and outputs:

1. **Calibrated per-relative likeness (0–100%)** anchored against an empirical LFW unrelated-face baseline.
2. **Relative percentage split** across selected relatives (temperature-scaled softmax over z-scores), with **"Balanced / Too close to call"** and **"Low overall resemblance"** badges.

## Privacy Guarantee

All uploaded images are processed **strictly in memory (RAM)** as NumPy RGB arrays. The pipeline never persists user photos to disk.

## Model Registry & Licensing

FamiliarFaces runs pure **`onnxruntime`** (no `insightface` C++ build, no PyTorch) with two wired backbones:

| Model ID | Source | License | Default? |
| :--- | :--- | :--- | :--- |
| `auraface_v1` | `fal/AuraFace-v1` (Hugging Face) | **Apache-2.0** (commercial-safe) | Yes |
| `buffalo_l` | InsightFace v0.7 release (`buffalo_l.zip`) | Non-commercial research only | Optional comparison |

## Quickstart

Requires `uv` (Python 3.12 is pinned via `.python-version`).

```bash
# Install pure-wheel dependencies
uv sync

# Run Milestone 1 offline checks
uv run ruff check src app scripts tests
uv run pytest -m "not integration"
```

After Milestone 2 (WS-1 / WS-2 / WS-3) is implemented:

```bash
# Prefetch both model packs into .cache/models/
uv run python scripts/prefetch_models.py --model all

# Generate LFW unrelated-pair calibration baselines
uv run python scripts/calibrate_lfw.py --model auraface_v1 --num-pairs 1000
uv run python scripts/calibrate_lfw.py --model buffalo_l --num-pairs 1000

# Launch interactive Gradio PoC
uv run python app/gradio_app.py
```

## Documentation

- [`docs/PLAN.md`](docs/PLAN.md) — Approved Lean PoC implementation plan, architecture, and workstreams.
- [`docs/roadmap.md`](docs/roadmap.md) — Deferred full blueprint complexity recorded as prioritized next-step jobs.
- [`.agents/agents/`](.agents/agents/) — Custom subagent role definitions with disjoint file ownership for parallel development.
