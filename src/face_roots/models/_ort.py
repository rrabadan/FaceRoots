"""ONNX Runtime InferenceSession creation with automatic CUDA/CPU provider selection."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def select_onnx_providers() -> list[str]:
    """Prefer CUDAExecutionProvider when available (e.g. ZeroGPU), falling back to CPU."""
    import onnxruntime as ort

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def create_onnx_session(onnx_path: Path) -> Any:
    """Create an onnxruntime.InferenceSession with safe CPU fallback."""
    import onnxruntime as ort

    providers = select_onnx_providers()
    try:
        return ort.InferenceSession(str(onnx_path), providers=providers)
    except Exception as exc:
        if providers == ["CPUExecutionProvider"]:
            raise
        logger.warning(
            "Failed to initialize ONNX session with %s (%s); falling back to CPUExecutionProvider.",
            providers,
            exc,
        )
        return ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
