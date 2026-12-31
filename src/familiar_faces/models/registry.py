"""Model registry and download helpers for auraface_v1 and buffalo_l."""

from __future__ import annotations

from pathlib import Path

from familiar_faces.config import DEFAULT_CACHE_DIR, MODEL_SPECS, ModelSpec
from familiar_faces.models.detector import SCRFDDetector
from familiar_faces.models.embedder import OnnxFaceEmbedder


def list_models() -> list[ModelSpec]:
    """Return all registered model specifications."""
    return list(MODEL_SPECS.values())


def get_model_spec(model_id: str) -> ModelSpec:
    """Look up a registered ModelSpec by model_id."""
    if model_id not in MODEL_SPECS:
        available = ", ".join(sorted(MODEL_SPECS))
        raise KeyError(f"Unknown model_id '{model_id}'. Available: {available}")
    return MODEL_SPECS[model_id]


def ensure_model_files(
    model_id: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[Path, Path]:
    """Download detector and embedder ONNX weights for model_id if missing.

    Returns (detector_onnx_path, embedder_onnx_path).
    """
    _ = get_model_spec(model_id)
    _ = cache_dir
    raise NotImplementedError("ensure_model_files will be implemented in WS-1.")


def create_detector(
    model_id: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    score_thresh: float = 0.5,
    nms_thresh: float = 0.4,
) -> SCRFDDetector:
    """Create a SCRFDDetector backed by the model pack's detector ONNX file."""
    det_path, _ = ensure_model_files(model_id, cache_dir=cache_dir)
    return SCRFDDetector(onnx_path=det_path, score_thresh=score_thresh, nms_thresh=nms_thresh)


def create_embedder(
    model_id: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> OnnxFaceEmbedder:
    """Create an OnnxFaceEmbedder backed by the model pack's recognition ONNX file."""
    spec = get_model_spec(model_id)
    _, emb_path = ensure_model_files(model_id, cache_dir=cache_dir)
    return OnnxFaceEmbedder(
        model_id=spec.model_id,
        onnx_path=emb_path,
        input_channel_order=spec.input_channel_order,
    )
