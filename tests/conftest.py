"""Shared pytest fixtures and deterministic fake detector/embedder implementations."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from familiar_faces.config import DEFAULT_MODEL_ID, EMBEDDING_DIM
from familiar_faces.scoring.metrics import l2_normalize
from familiar_faces.types import DetectedFace


def make_landmarks(
    cx: float = 128.0,
    cy: float = 128.0,
    scale: float = 1.0,
) -> np.ndarray:
    """Create plausible 5-point landmarks centered at (cx, cy)."""
    offsets = np.array(
        [
            [-22.0, -18.0],
            [22.0, -18.0],
            [0.0, 2.0],
            [-18.0, 26.0],
            [18.0, 26.0],
        ],
        dtype=np.float32,
    )
    return (offsets * scale + np.array([cx, cy], dtype=np.float32)).astype(np.float32)


def make_face(
    bbox: tuple[float, float, float, float] = (64.0, 64.0, 192.0, 192.0),
    score: float = 0.99,
) -> DetectedFace:
    """Create a DetectedFace with centered 5-point landmarks inside bbox."""
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    face_size = float(min(width, height))
    scale = max(face_size / 128.0, 0.25)
    return DetectedFace(
        bbox=bbox,
        score=score,
        landmarks_5=make_landmarks(cx=cx, cy=cy, scale=scale),
        face_size_px=face_size,
    )


def make_tagged_rgb(tag: int, width: int = 256, height: int = 256) -> np.ndarray:
    """Create an in-memory uint8 RGB image tagged by a uniform pixel value."""
    val = int(tag) % 256
    return np.full((height, width, 3), val, dtype=np.uint8)


def make_unit_vector(dim: int = EMBEDDING_DIM, seed: int = 0) -> np.ndarray:
    """Create a deterministic L2-normalized float32 vector."""
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal(dim))


class FakeDetector:
    """Deterministic fake FaceDetector returning configurable faces per image."""

    def __init__(
        self,
        handler: Callable[[np.ndarray], list[DetectedFace]] | None = None,
    ) -> None:
        self._handler = handler

    def detect(self, image_rgb: np.ndarray) -> list[DetectedFace]:
        if self._handler is not None:
            return self._handler(image_rgb)
        return [make_face()]


class FakeEmbedder:
    """Deterministic fake FaceEmbedder keyed by top-left pixel value (tag)."""

    def __init__(
        self,
        vectors_by_tag: dict[int, np.ndarray] | None = None,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> None:
        self._model_id = model_id
        self._vectors_by_tag = vectors_by_tag or {}

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed(self, aligned_rgb_112: np.ndarray) -> np.ndarray:
        tag = int(aligned_rgb_112[56, 56, 0])
        if tag in self._vectors_by_tag:
            return l2_normalize(self._vectors_by_tag[tag])
        return make_unit_vector(seed=tag + 1000)
