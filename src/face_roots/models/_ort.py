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
    active_fallback = providers
    try:
        session = ort.InferenceSession(str(onnx_path), providers=providers)
    except Exception as exc:
        if providers == ["CPUExecutionProvider"]:
            raise
        logger.warning(
            "Failed to initialize ONNX session with %s (%s); falling back to CPUExecutionProvider.",
            providers,
            exc,
        )
        active_fallback = ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(onnx_path), providers=active_fallback)

    get_providers = getattr(session, "get_providers", None)
    active = get_providers() if callable(get_providers) else active_fallback
    logger.info("Initialized ONNX session for %s with providers=%s", onnx_path.name, active)
    return session
