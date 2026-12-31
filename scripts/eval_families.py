"""Evaluate local family folders and optional KinFaceW-II pairs (implemented in WS-2)."""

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
        description="Evaluate calibrated similarity on local family folders or KinFaceW-II."
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_SPECS.keys()),
        default=DEFAULT_MODEL_ID,
        help="Model backbone to evaluate.",
    )
    parser.add_argument(
        "--families-dir",
        type=Path,
        default=None,
        help="Optional local folder of family subdirectories.",
    )
    parser.add_argument(
        "--kinfacew-dir",
        type=Path,
        default=None,
        help="Optional local KinFaceW-II directory (F-S/F-D/M-S/M-D breakdown).",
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
        help="Directory containing calibration JSON profiles.",
    )
    return parser


def main() -> None:
    _ = build_parser().parse_args()
    raise NotImplementedError("scripts/eval_families.py will be implemented in WS-2.")


if __name__ == "__main__":
    main()
