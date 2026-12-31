"""Pure-ONNX SCRFD-10GF face detector skeleton (implemented in WS-1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from familiar_faces.types import DetectedFace


class SCRFDDetector:
    """SCRFD face detector backed by onnxruntime (no insightface dependency)."""

    def __init__(
        self,
        onnx_path: Path,
        score_thresh: float = 0.5,
        nms_thresh: float = 0.4,
        input_size: tuple[int, int] = (640, 640),
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.input_size = input_size

    def detect(self, image_rgb: np.ndarray) -> list[DetectedFace]:
        """Detect faces and 5-point landmarks in an (H, W, 3) uint8 RGB image."""
        raise NotImplementedError("SCRFDDetector.detect will be implemented in WS-1.")
