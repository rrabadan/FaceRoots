"""Pure-ONNX face embedder backed by CPU onnxruntime."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from familiar_faces.config import EMBEDDING_DIM
from familiar_faces.models.align import ALIGNED_SIZE

EMBEDDER_MEAN = 127.5
EMBEDDER_STD = 127.5


def preprocess_aligned_face(
    aligned_rgb_112: np.ndarray,
    input_channel_order: Literal["rgb", "bgr"] = "rgb",
) -> np.ndarray:
    """Validate and convert a (112, 112, 3) uint8 RGB crop into an NCHW float32 tensor."""
    if input_channel_order not in ("rgb", "bgr"):
        raise ValueError(
            f"input_channel_order must be 'rgb' or 'bgr', got {input_channel_order!r}"
        )
    if not isinstance(aligned_rgb_112, np.ndarray):
        raise ValueError(
            f"Expected numpy.ndarray aligned crop, got {type(aligned_rgb_112).__name__}"
        )
    expected_shape = (ALIGNED_SIZE, ALIGNED_SIZE, 3)
    if aligned_rgb_112.shape != expected_shape:
        raise ValueError(
            f"Expected aligned face shape {expected_shape}, got {aligned_rgb_112.shape}"
        )
    if aligned_rgb_112.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 aligned face crop, got dtype {aligned_rgb_112.dtype}"
        )

    image = aligned_rgb_112[:, :, ::-1] if input_channel_order == "bgr" else aligned_rgb_112
    normalized = (image.astype(np.float32) - EMBEDDER_MEAN) / EMBEDDER_STD
    blob = np.transpose(normalized, (2, 0, 1))[np.newaxis, ...]
    return np.ascontiguousarray(blob, dtype=np.float32)


class OnnxFaceEmbedder:
    """ArcFace / AuraFace ONNX embedder returning L2-normalized 512-d embeddings."""

    def __init__(
        self,
        model_id: str,
        onnx_path: Path,
        input_channel_order: Literal["rgb", "bgr"] = "rgb",
        session: Any | None = None,
    ) -> None:
        if input_channel_order not in ("rgb", "bgr"):
            raise ValueError(
                f"input_channel_order must be 'rgb' or 'bgr', got {input_channel_order!r}"
            )
        self._model_id = model_id
        self.onnx_path = Path(onnx_path)
        self.input_channel_order: Literal["rgb", "bgr"] = input_channel_order

        if session is not None:
            self._session = session
        else:
            if not self.onnx_path.is_file():
                raise FileNotFoundError(f"Embedder ONNX file not found: {self.onnx_path}")
            import onnxruntime as ort

            self._session = ort.InferenceSession(
                str(self.onnx_path),
                providers=["CPUExecutionProvider"],
            )

        self._input_name = self._session.get_inputs()[0].name

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed(self, aligned_rgb_112: np.ndarray) -> np.ndarray:
        """Return an L2-normalized float32 embedding for a (112, 112, 3) uint8 RGB crop."""
        blob = preprocess_aligned_face(
            aligned_rgb_112,
            input_channel_order=self.input_channel_order,
        )
        outputs = self._session.run(None, {self._input_name: blob})
        if not outputs:
            raise RuntimeError(f"Embedder '{self._model_id}' returned no output tensors")

        raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        if raw.shape != (EMBEDDING_DIM,):
            raise ValueError(
                f"Expected ({EMBEDDING_DIM},) embedding from '{self._model_id}', got {raw.shape}"
            )
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"Embedder '{self._model_id}' produced non-finite embedding values")

        norm = float(np.linalg.norm(raw))
        if not np.isfinite(norm) or norm <= 0.0:
            raise ValueError(f"Embedder '{self._model_id}' produced a zero-norm embedding")

        return np.ascontiguousarray(raw / norm, dtype=np.float32)
