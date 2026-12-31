"""FamiliarFaces: ephemeral computer-vision PoC for calibrated family facial similarity."""

from familiar_faces.config import DEFAULT_MODEL_ID, MODEL_SPECS, ModelSpec
from familiar_faces.pipeline import FamilySimilarityPipeline
from familiar_faces.types import (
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
