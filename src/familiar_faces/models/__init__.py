"""Pure-ONNX face detection, alignment, and embedding registry."""

from familiar_faces.models.align import ARCFACE_DST_LANDMARKS_112, align_face_112
from familiar_faces.models.detector import SCRFDDetector
from familiar_faces.models.embedder import OnnxFaceEmbedder
from familiar_faces.models.registry import (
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
