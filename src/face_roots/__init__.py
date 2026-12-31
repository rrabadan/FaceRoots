"""FaceRoots: ephemeral computer-vision PoC for calibrated family facial similarity."""

from face_roots.config import DEFAULT_MODEL_ID, MODEL_SPECS, ModelSpec
from face_roots.pipeline import FamilySimilarityPipeline
from face_roots.types import (
    CalibrationProfile,
    ComparisonResult,
    DetectedFace,
    FaceDetector,
    FaceEmbedder,
    PersonEmbedding,
    PersonInput,
    QualityWarning,
    RelativeScore,
)

__all__ = [
    "DEFAULT_MODEL_ID",
    "MODEL_SPECS",
    "CalibrationProfile",
    "ComparisonResult",
    "DetectedFace",
    "FaceDetector",
    "FaceEmbedder",
    "FamilySimilarityPipeline",
    "ModelSpec",
    "PersonEmbedding",
    "PersonInput",
    "QualityWarning",
    "RelativeScore",
]
