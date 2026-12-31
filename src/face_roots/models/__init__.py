"""Pure-ONNX face detection, alignment, and embedding registry."""

from face_roots.models.align import ARCFACE_DST_LANDMARKS_112, align_face_112
from face_roots.models.detector import SCRFDDetector
from face_roots.models.embedder import OnnxFaceEmbedder
from face_roots.models.registry import (
    create_detector,
    create_embedder,
    ensure_model_files,
    get_model_spec,
    list_models,
)

__all__ = [
    "ARCFACE_DST_LANDMARKS_112",
    "OnnxFaceEmbedder",
    "SCRFDDetector",
    "align_face_112",
    "create_detector",
    "create_embedder",
    "ensure_model_files",
    "get_model_spec",
    "list_models",
]
