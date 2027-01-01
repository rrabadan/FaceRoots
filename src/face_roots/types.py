"""Frozen cross-module contracts and Protocol interfaces for FaceRoots."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class QualityWarning(StrEnum):
    """Soft quality warnings emitted during face detection and preprocessing."""

    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    SMALL_FACE = "small_face"


@dataclass(frozen=True, slots=True)
class DetectedFace:
    """Single detected face in an RGB image with 5-point facial landmarks."""

    bbox: tuple[float, float, float, float]
    score: float
    landmarks_5: np.ndarray  # float32 shape (5, 2) in (x, y) pixel coords
    face_size_px: float

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass(frozen=True, slots=True)
class PersonInput:
    """In-memory RGB photos belonging to a single person (subject or relative)."""

    person_id: str
    label: str
    images_rgb: Sequence[np.ndarray]


@dataclass(frozen=True, slots=True)
class PersonEmbedding:
    """Aggregated L2-normalized embedding and diagnostics for a single person."""

    person_id: str
    label: str
    embedding: np.ndarray  # float32 L2-normalized shape (512,)
    num_photos_used: int
    num_photos_input: int
    warnings: tuple[str, ...]
    aligned_crops: tuple[np.ndarray, ...]
    photo_embeddings: tuple[np.ndarray, ...] = ()


class CalibrationProfile(BaseModel):
    """Empirical calibration parameters for converting cosine similarity to UI scores."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    mu_unrel: float = 0.02
    sigma_unrel: float = Field(default=0.09, gt=0.0)
    logistic_midpoint_z: float = 3.0
    logistic_slope: float = 0.85
    softmax_temperature: float = Field(default=1.0, gt=0.0)
    balanced_delta_z: float = Field(default=0.5, ge=0.0)
    low_match_min_z: float = 1.5
    num_pairs: int = Field(default=0, ge=0)


@dataclass(frozen=True, slots=True)
class RelativeScore:
    """Calibrated similarity metrics between a subject and one reference relative."""

    relative_id: str
    label: str
    raw_cosine: float
    z_score: float
    calibrated_likeness_pct: float
    relative_share_pct: float


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    """Full comparison result for one subject against one or more relatives."""

    model_id: str
    subject_id: str
    subject_label: str
    scores: tuple[RelativeScore, ...]
    winner_label: str | None
    is_balanced: bool
    is_low_overall_match: bool
    warnings: tuple[str, ...]
    subject_embedding: PersonEmbedding
    relative_embeddings: tuple[PersonEmbedding, ...]


@runtime_checkable
class FaceDetector(Protocol):
    """Protocol implemented by face detectors (real ONNX SCRFD or test fakes)."""

    def detect(self, image_rgb: np.ndarray) -> list[DetectedFace]:
        """Detect faces in an (H, W, 3) uint8 RGB image."""
        ...


@runtime_checkable
class FaceEmbedder(Protocol):
    """Protocol implemented by face embedders (real ONNX backbones or test fakes)."""

    @property
    def model_id(self) -> str:
        """Identifier matching a key in MODEL_SPECS."""
        ...

    def embed(self, aligned_rgb_112: np.ndarray) -> np.ndarray:
        """Return an L2-normalized float32 embedding for a (112, 112, 3) uint8 RGB crop."""
        ...
