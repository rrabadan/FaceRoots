"""Download ONNX weights for auraface_v1 and/or buffalo_l into the local cache."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from familiar_faces.config import DEFAULT_CACHE_DIR, MODEL_SPECS
from familiar_faces.models.registry import ensure_model_files, get_model_spec


def _format_size_mb(path: Path) -> str:
    size_mb = path.stat().st_size / (1024.0 * 1024.0)
    return f"{size_mb:.1f} MiB"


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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    targets = list(MODEL_SPECS.keys()) if args.model == "all" else [args.model]
    cache_dir: Path = args.cache_dir
    had_error = False

    for model_id in targets:
        spec = get_model_spec(model_id)
        print(f"[{model_id}] Ensuring {spec.display_name} in {cache_dir / model_id} ...")
        try:
            det_path, emb_path = ensure_model_files(model_id, cache_dir=cache_dir)
        except Exception as exc:
            print(f"[{model_id}] ERROR: failed to prefetch model files: {exc}", file=sys.stderr)
            had_error = True
            continue

        print(
            f"[{model_id}] Ready: "
            f"detector={det_path} ({_format_size_mb(det_path)}), "
            f"embedder={emb_path} ({_format_size_mb(emb_path)})"
        )

    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
