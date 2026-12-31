"""Estimate LFW unrelated-pair calibration baseline for a model (implemented in WS-2)."""

from __future__ import annotations

import argparse
from pathlib import Path

from familiar_faces.config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CALIBRATION_DIR,
    DEFAULT_MODEL_ID,
    MODEL_SPECS,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute LFW unrelated-pair calibration baseline JSON."
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_SPECS.keys()),
        default=DEFAULT_MODEL_ID,
        help="Model backbone to calibrate.",
    )
    parser.add_argument(
        "--num-pairs",
        type=int,
        default=1000,
        help="Number of unrelated pairs to sample from LFW.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory containing cached ONNX weights.",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=DEFAULT_CALIBRATION_DIR,
        help="Directory to write <model_id>.json calibration profile.",
    )
    return parser


def main() -> None:
    _ = build_parser().parse_args()
    raise NotImplementedError("scripts/calibrate_lfw.py will be implemented in WS-2.")


if __name__ == "__main__":
    main()
