"""Pure-ONNX SCRFD-10GF face detector backed by CPU onnxruntime."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from face_roots.types import DetectedFace

DEFAULT_STRIDES: tuple[int, ...] = (8, 16, 32)
DEFAULT_NUM_ANCHORS = 2
NUM_LANDMARKS = 5
INPUT_MEAN = 127.5
INPUT_STD = 128.0


def _validate_rgb_image(image_rgb: np.ndarray) -> None:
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


def _letterbox_resize(
    image_rgb: np.ndarray,
    input_size: tuple[int, int],
) -> tuple[np.ndarray, float, float]:
    """Resize preserving aspect ratio onto a zero-padded top-left canvas.

    Returns (canvas_rgb, scale_x, scale_y) where canvas_rgb has shape (input_h, input_w, 3).
    """
    input_w, input_h = input_size
    orig_h, orig_w = image_rgb.shape[:2]

    ratio = min(float(input_w) / float(orig_w), float(input_h) / float(orig_h))
    new_w = max(1, min(input_w, int(round(orig_w * ratio))))
    new_h = max(1, min(input_h, int(round(orig_h * ratio))))

    interpolation = (
        cv2.INTER_AREA if (new_w < orig_w or new_h < orig_h) else cv2.INTER_LINEAR
    )
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=interpolation)
    canvas = np.zeros((input_h, input_w, 3), dtype=np.uint8)
    canvas[:new_h, :new_w, :] = resized

    scale_x = float(new_w) / float(orig_w)
    scale_y = float(new_h) / float(orig_h)
    return canvas, scale_x, scale_y


def _preprocess_blob(canvas_rgb: np.ndarray) -> np.ndarray:
    """Normalize an RGB canvas via (x - 127.5) / 128.0 into an NCHW float32 tensor."""
    normalized = (canvas_rgb.astype(np.float32) - INPUT_MEAN) / INPUT_STD
    blob = np.transpose(normalized, (2, 0, 1))[np.newaxis, ...]
    return np.ascontiguousarray(blob, dtype=np.float32)


def generate_anchor_centers(
    feat_h: int,
    feat_w: int,
    stride: int,
    num_anchors: int = DEFAULT_NUM_ANCHORS,
) -> np.ndarray:
    """Generate (feat_h * feat_w * num_anchors, 2) anchor center coordinates in (x, y) order."""
    ys, xs = np.mgrid[:feat_h, :feat_w]
    centers = np.stack([xs, ys], axis=-1).astype(np.float32) * float(stride)
    if num_anchors > 1:
        centers = np.repeat(centers[:, :, np.newaxis, :], num_anchors, axis=2)
    return np.ascontiguousarray(centers.reshape(-1, 2), dtype=np.float32)


def distance2bbox(
    points: np.ndarray,
    distance: np.ndarray,
    max_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Decode SCRFD (left, top, right, bottom) distances into (x1, y1, x2, y2) boxes."""
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    if max_shape is not None:
        max_h, max_w = max_shape
        x1 = np.clip(x1, 0.0, float(max_w))
        y1 = np.clip(y1, 0.0, float(max_h))
        x2 = np.clip(x2, 0.0, float(max_w))
        y2 = np.clip(y2, 0.0, float(max_h))
    return np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)


def distance2kps(
    points: np.ndarray,
    distance: np.ndarray,
    max_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Decode SCRFD landmark offsets into flat (N, 2 * K) keypoint coordinates."""
    if distance.shape[1] % 2 != 0:
        raise ValueError(f"Expected even keypoint distance width, got {distance.shape[1]}")

    preds: list[np.ndarray] = []
    for idx in range(0, distance.shape[1], 2):
        px = points[:, 0] + distance[:, idx]
        py = points[:, 1] + distance[:, idx + 1]
        if max_shape is not None:
            max_h, max_w = max_shape
            px = np.clip(px, 0.0, float(max_w))
            py = np.clip(py, 0.0, float(max_h))
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1).astype(np.float32)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    """Run greedy IoU non-maximum suppression and return kept indices sorted by score desc."""
    if boxes.shape[0] == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = np.argsort(scores)[::-1]
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h

        union = areas[i] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)
        order = rest[iou <= iou_thresh]

    return keep


def _normalize_output_array(raw: np.ndarray) -> np.ndarray:
    """Convert SCRFD 2D (N, C) or batched 3D (1, N, C) outputs to float32 (N, C)."""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 3D SCRFD output, got shape {arr.shape}")
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (N, C) or 3D (1, N, C) SCRFD output, got shape {arr.shape}")
    return arr


def _group_outputs_by_stride(
    outputs: Sequence[np.ndarray],
    input_size: tuple[int, int],
    strides: Sequence[int],
    num_anchors: int,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Map SCRFD's 9 output tensors (any ordering, 2D or 3D) to per-stride (score, bbox, kps)."""
    expected_count = len(strides) * 3
    if len(outputs) != expected_count:
        raise ValueError(
            f"Expected {expected_count} SCRFD outputs for strides {tuple(strides)}, "
            f"got {len(outputs)}"
        )

    input_w, input_h = input_size
    by_shape: dict[tuple[int, int], np.ndarray] = {}
    for raw in outputs:
        arr = _normalize_output_array(raw)
        key = (int(arr.shape[0]), int(arr.shape[1]))
        if key in by_shape:
            raise ValueError(f"Duplicate SCRFD output tensor shape {key}")
        by_shape[key] = arr

    grouped: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    kps_cols = NUM_LANDMARKS * 2
    for stride in strides:
        feat_h = input_h // stride
        feat_w = input_w // stride
        num_rows = feat_h * feat_w * num_anchors
        score_key = (num_rows, 1)
        bbox_key = (num_rows, 4)
        kps_key = (num_rows, kps_cols)
        if score_key not in by_shape or bbox_key not in by_shape or kps_key not in by_shape:
            raise ValueError(
                f"Missing SCRFD outputs for stride {stride} "
                f"(expected shapes {score_key}, {bbox_key}, {kps_key}; "
                f"got {sorted(by_shape.keys())})"
            )
        grouped[stride] = (by_shape[score_key], by_shape[bbox_key], by_shape[kps_key])

    return grouped


def decode_scrfd_outputs(
    outputs: Sequence[np.ndarray],
    orig_size: tuple[int, int],
    scale_x: float,
    scale_y: float,
    input_size: tuple[int, int] = (640, 640),
    score_thresh: float = 0.5,
    nms_thresh: float = 0.4,
    strides: Sequence[int] = DEFAULT_STRIDES,
    num_anchors: int = DEFAULT_NUM_ANCHORS,
) -> list[DetectedFace]:
    """Decode raw SCRFD-10GF outputs into NMS-filtered, rescaled DetectedFace instances."""
    if scale_x <= 0.0 or scale_y <= 0.0:
        raise ValueError(
            f"Scale factors must be positive, got scale_x={scale_x}, scale_y={scale_y}"
        )

    orig_h, orig_w = orig_size
    input_w, input_h = input_size
    grouped = _group_outputs_by_stride(outputs, input_size, strides, num_anchors)

    all_scores: list[np.ndarray] = []
    all_bboxes: list[np.ndarray] = []
    all_kps: list[np.ndarray] = []

    for stride in strides:
        score_arr, bbox_arr, kps_arr = grouped[stride]
        scores = score_arr[:, 0]
        keep_mask = np.isfinite(scores) & (scores >= score_thresh)
        if not np.any(keep_mask):
            continue

        feat_h = input_h // stride
        feat_w = input_w // stride
        centers = generate_anchor_centers(feat_h, feat_w, stride, num_anchors=num_anchors)

        sel_centers = centers[keep_mask]
        sel_scores = scores[keep_mask]
        sel_bbox_dists = bbox_arr[keep_mask] * float(stride)
        sel_kps_dists = kps_arr[keep_mask] * float(stride)

        bboxes = distance2bbox(sel_centers, sel_bbox_dists)
        kps = distance2kps(sel_centers, sel_kps_dists).reshape(-1, NUM_LANDMARKS, 2)

        all_scores.append(sel_scores)
        all_bboxes.append(bboxes)
        all_kps.append(kps)

    if not all_scores:
        return []

    scores_cat = np.concatenate(all_scores, axis=0)
    bboxes_cat = np.concatenate(all_bboxes, axis=0)
    kps_cat = np.concatenate(all_kps, axis=0)

    # Rescale from letterbox canvas coordinates to original image pixel space and clip.
    bboxes_cat[:, [0, 2]] = np.clip(bboxes_cat[:, [0, 2]] / scale_x, 0.0, float(orig_w))
    bboxes_cat[:, [1, 3]] = np.clip(bboxes_cat[:, [1, 3]] / scale_y, 0.0, float(orig_h))
    kps_cat[:, :, 0] = np.clip(kps_cat[:, :, 0] / scale_x, 0.0, float(orig_w))
    kps_cat[:, :, 1] = np.clip(kps_cat[:, :, 1] / scale_y, 0.0, float(orig_h))

    valid_mask = (
        np.all(np.isfinite(bboxes_cat), axis=1)
        & np.all(np.isfinite(kps_cat), axis=(1, 2))
        & (bboxes_cat[:, 2] > bboxes_cat[:, 0])
        & (bboxes_cat[:, 3] > bboxes_cat[:, 1])
    )
    if not np.any(valid_mask):
        return []

    scores_cat = scores_cat[valid_mask]
    bboxes_cat = bboxes_cat[valid_mask]
    kps_cat = kps_cat[valid_mask]

    keep_indices = nms(bboxes_cat, scores_cat, iou_thresh=nms_thresh)
    faces: list[DetectedFace] = []
    for idx in keep_indices:
        x1, y1, x2, y2 = (float(v) for v in bboxes_cat[idx])
        width = x2 - x1
        height = y2 - y1
        faces.append(
            DetectedFace(
                bbox=(x1, y1, x2, y2),
                score=float(scores_cat[idx]),
                landmarks_5=np.ascontiguousarray(kps_cat[idx], dtype=np.float32),
                face_size_px=float(min(width, height)),
            )
        )

    faces.sort(key=lambda f: f.score, reverse=True)
    return faces


class SCRFDDetector:
    """SCRFD face detector backed by CPU onnxruntime (no insightface dependency)."""

    def __init__(
        self,
        onnx_path: Path,
        score_thresh: float = 0.5,
        nms_thresh: float = 0.4,
        input_size: tuple[int, int] = (640, 640),
        pad_retry_ratio: float = 0.25,
        session: Any | None = None,
    ) -> None:
        if not 0.0 <= score_thresh <= 1.0:
            raise ValueError(f"score_thresh must be in [0, 1], got {score_thresh}")
        if not 0.0 <= nms_thresh <= 1.0:
            raise ValueError(f"nms_thresh must be in [0, 1], got {nms_thresh}")
        if not math.isfinite(pad_retry_ratio) or pad_retry_ratio < 0.0:
            raise ValueError(
                f"pad_retry_ratio must be finite and >= 0, got {pad_retry_ratio}"
            )
        input_w, input_h = input_size
        max_stride = max(DEFAULT_STRIDES)
        if input_w <= 0 or input_h <= 0 or input_w % max_stride != 0 or input_h % max_stride != 0:
            raise ValueError(
                f"input_size must be positive multiples of {max_stride}, got {input_size}"
            )

        self.onnx_path = Path(onnx_path)
        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.input_size = (int(input_w), int(input_h))
        self.pad_retry_ratio = float(pad_retry_ratio)
        self.strides = DEFAULT_STRIDES
        self.num_anchors = DEFAULT_NUM_ANCHORS

        if session is not None:
            self._session = session
        else:
            if not self.onnx_path.is_file():
                raise FileNotFoundError(f"Detector ONNX file not found: {self.onnx_path}")
            import onnxruntime as ort

            self._session = ort.InferenceSession(
                str(self.onnx_path),
                providers=["CPUExecutionProvider"],
            )

        self._input_name = self._session.get_inputs()[0].name

    def _detect_once(self, image_rgb: np.ndarray) -> list[DetectedFace]:
        orig_h, orig_w = image_rgb.shape[:2]
        canvas, scale_x, scale_y = _letterbox_resize(image_rgb, self.input_size)
        blob = _preprocess_blob(canvas)
        outputs = self._session.run(None, {self._input_name: blob})

        return decode_scrfd_outputs(
            outputs=outputs,
            orig_size=(orig_h, orig_w),
            scale_x=scale_x,
            scale_y=scale_y,
            input_size=self.input_size,
            score_thresh=self.score_thresh,
            nms_thresh=self.nms_thresh,
            strides=self.strides,
            num_anchors=self.num_anchors,
        )

    def detect(self, image_rgb: np.ndarray) -> list[DetectedFace]:
        """Detect faces and 5-point landmarks in an (H, W, 3) uint8 RGB image.

        When the initial pass finds zero faces and ``pad_retry_ratio > 0``, retries once on
        a zero-padded border image to recover tightly cropped faces. Images with no face
        therefore run the detector twice; pass ``pad_retry_ratio=0.0`` to disable the retry.
        """
        _validate_rgb_image(image_rgb)
        faces = self._detect_once(image_rgb)
        if faces or self.pad_retry_ratio <= 0.0:
            return faces

        orig_h, orig_w = image_rgb.shape[:2]
        pad_y = max(16, int(round(orig_h * self.pad_retry_ratio)))
        pad_x = max(16, int(round(orig_w * self.pad_retry_ratio)))
        padded = cv2.copyMakeBorder(
            image_rgb,
            pad_y,
            pad_y,
            pad_x,
            pad_x,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        padded_faces = self._detect_once(padded)
        if not padded_faces:
            return []

        unpadded: list[DetectedFace] = []
        for face in padded_faces:
            x1, y1, x2, y2 = face.bbox
            nx1 = max(0.0, min(float(orig_w), x1 - pad_x))
            ny1 = max(0.0, min(float(orig_h), y1 - pad_y))
            nx2 = max(0.0, min(float(orig_w), x2 - pad_x))
            ny2 = max(0.0, min(float(orig_h), y2 - pad_y))
            raw_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            clipped_area = max(0.0, nx2 - nx1) * max(0.0, ny2 - ny1)
            if nx2 <= nx1 or ny2 <= ny1 or raw_area <= 0.0 or clipped_area < 0.5 * raw_area:
                continue
            lm = face.landmarks_5.copy()
            lm[:, 0] -= float(pad_x)
            lm[:, 1] -= float(pad_y)
            unpadded.append(
                DetectedFace(
                    bbox=(nx1, ny1, nx2, ny2),
                    score=face.score,
                    landmarks_5=np.ascontiguousarray(lm, dtype=np.float32),
                    face_size_px=float(min(nx2 - nx1, ny2 - ny1)),
                )
            )

        unpadded.sort(key=lambda f: f.score, reverse=True)
        return unpadded
