"""Download ONNX weights for auraface_v1 and/or buffalo_l (implemented in WS-1)."""

from __future__ import annotations

import argparse
from pathlib import Path

from familiar_faces.config import DEFAULT_CACHE_DIR, MODEL_SPECS
from familiar_faces.models.registry import ensure_model_files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prefetch FamiliarFaces ONNX model files.")
    parser.add_argument(
        "--model",
        choices=[*MODEL_SPECS.keys(), "all"],
        default="all",
        help="Model pack to download into cache directory.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory where model weights are cached.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    targets = list(MODEL_SPECS.keys()) if args.model == "all" else [args.model]
    for model_id in targets:
        det_path, emb_path = ensure_model_files(model_id, cache_dir=args.cache_dir)
        print(f"[{model_id}] detector={det_path} embedder={emb_path}")


if __name__ == "__main__":
    main()
