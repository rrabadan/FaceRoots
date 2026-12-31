"""Pure-ONNX face embedder skeleton (implemented in WS-1)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np


class OnnxFaceEmbedder:
    """ArcFace / AuraFace ONNX embedder returning L2-normalized 512-d embeddings."""

    def __init__(
        self,
        model_id: str,
        onnx_path: Path,
        input_channel_order: Literal["rgb", "bgr"] = "rgb",
    ) -> None:
        self._model_id = model_id
        self.onnx_path = Path(onnx_path)
        self.input_channel_order = input_channel_order

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed(self, aligned_rgb_112: np.ndarray) -> np.ndarray:
        """Return an L2-normalized float32 embedding for a (112, 112, 3) uint8 RGB crop."""
        raise NotImplementedError("OnnxFaceEmbedder.embed will be implemented in WS-1.")
