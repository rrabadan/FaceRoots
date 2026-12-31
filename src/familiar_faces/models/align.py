"""5-point affine face alignment to the canonical 112x112 ArcFace template."""

from __future__ import annotations

import cv2
import numpy as np

# Standard ArcFace 112x112 5-point destination landmarks:
# left eye, right eye, nose tip, left mouth corner, right mouth corner.
ARCFACE_DST_LANDMARKS_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

ALIGNED_SIZE = 112


def align_face_112(image_rgb: np.ndarray, landmarks_5: np.ndarray) -> np.ndarray:
    """Warp an RGB image using 5 facial landmarks into a (112, 112, 3) uint8 RGB crop."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {image_rgb.shape}")

    src = np.asarray(landmarks_5, dtype=np.float32)
    if src.shape != (5, 2):
        raise ValueError(f"Expected landmarks_5 shape (5, 2), got {src.shape}")

    transform, _ = cv2.estimateAffinePartial2D(
        src,
        ARCFACE_DST_LANDMARKS_112,
        method=cv2.LMEDS,
    )
    if transform is None:
        raise ValueError("Failed to estimate 5-point similarity transform for face alignment")

    aligned = cv2.warpAffine(
        image_rgb,
        transform,
        (ALIGNED_SIZE, ALIGNED_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return np.ascontiguousarray(aligned, dtype=np.uint8)
