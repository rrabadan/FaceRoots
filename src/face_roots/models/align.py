"""5-point Umeyama similarity alignment to the canonical 112x112 ArcFace template."""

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


def _validate_landmarks(landmarks_5: np.ndarray) -> np.ndarray:
    """Validate and return 5-point facial landmarks as a contiguous float64 (5, 2) array."""
    src = np.asarray(landmarks_5, dtype=np.float64)
    if src.shape != (5, 2):
        raise ValueError(f"Expected landmarks_5 shape (5, 2), got {src.shape}")
    if not np.all(np.isfinite(src)):
        raise ValueError("landmarks_5 must contain only finite coordinates")
    return np.ascontiguousarray(src, dtype=np.float64)


def estimate_alignment_matrix(landmarks_5: np.ndarray) -> np.ndarray:
    """Estimate the exact deterministic 2x3 Umeyama similarity transform to 112x112 template."""
    src = _validate_landmarks(landmarks_5)
    dst = np.asarray(ARCFACE_DST_LANDMARKS_112, dtype=np.float64)

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    src_var = float(np.mean(np.sum(src_demean**2, axis=1)))
    if not np.isfinite(src_var) or src_var <= 1e-8:
        raise ValueError("Degenerate landmarks_5: points are coincident or zero-variance")

    _, singular_values, _ = np.linalg.svd(src_demean, full_matrices=False)
    if singular_values[0] <= 1e-8 or singular_values[1] <= 1e-6 * singular_values[0]:
        raise ValueError("Degenerate landmarks_5: points are collinear")

    cov = (dst_demean.T @ src_demean) / float(src.shape[0])
    u, d, vt = np.linalg.svd(cov)

    signs = np.ones(2, dtype=np.float64)
    if float(np.linalg.det(u) * np.linalg.det(vt)) < 0.0:
        signs[1] = -1.0

    rotation = u @ np.diag(signs) @ vt
    scale = float(np.sum(d * signs) / src_var)
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Degenerate landmarks_5: similarity scale must be strictly positive")

    linear = scale * rotation
    translation = dst_mean - linear @ src_mean

    matrix = np.empty((2, 3), dtype=np.float64)
    matrix[:, :2] = linear
    matrix[:, 2] = translation
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Estimated similarity transform contains non-finite values")
    return matrix


def align_face_112(image_rgb: np.ndarray, landmarks_5: np.ndarray) -> np.ndarray:
    """Warp an RGB image using 5 facial landmarks into a (112, 112, 3) uint8 RGB crop."""
    if not isinstance(image_rgb, np.ndarray):
        raise ValueError(f"Expected numpy.ndarray RGB image, got {type(image_rgb).__name__}")
    if (
        image_rgb.ndim != 3
        or image_rgb.shape[2] != 3
        or image_rgb.shape[0] == 0
        or image_rgb.shape[1] == 0
    ):
        raise ValueError(f"Expected non-empty (H, W, 3) RGB image, got shape {image_rgb.shape}")
    if image_rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB image, got dtype {image_rgb.dtype}")

    transform = estimate_alignment_matrix(landmarks_5)
    scale = float(np.linalg.norm(transform[:, 0]))
    work_image = image_rgb
    work_transform = transform

    if scale < 0.5:
        orig_h, orig_w = image_rgb.shape[:2]
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        if new_w < orig_w or new_h < orig_h:
            work_image = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            sx = float(new_w) / float(orig_w)
            sy = float(new_h) / float(orig_h)
            work_transform = transform.copy()
            work_transform[:, 0] = transform[:, 0] / sx
            work_transform[:, 1] = transform[:, 1] / sy
            work_transform[:, 2] = (
                transform[:, 2]
                + transform[:, 0] * (0.5 / sx - 0.5)
                + transform[:, 1] * (0.5 / sy - 0.5)
            )

    aligned = cv2.warpAffine(
        work_image,
        work_transform,
        (ALIGNED_SIZE, ALIGNED_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return np.ascontiguousarray(aligned, dtype=np.uint8)
