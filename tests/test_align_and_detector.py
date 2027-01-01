"""Offline unit tests for alignment, SCRFD decoding, ONNX embedder, and model registry."""

from __future__ import annotations

import ast
import io
import math
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from face_roots.config import EMBEDDING_DIM, MODEL_SPECS
from face_roots.models import align as align_mod
from face_roots.models import detector as det_mod
from face_roots.models import embedder as emb_mod
from face_roots.models import registry as reg_mod
from face_roots.types import FaceDetector, FaceEmbedder
from scripts import prefetch_models


class _FakeTensorMeta:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeOnnxSession:
    """Minimal fake onnxruntime.InferenceSession capturing input tensors."""

    def __init__(self, outputs: list[np.ndarray], input_name: str = "input.1") -> None:
        self._outputs = outputs
        self._input_name = input_name
        self.calls: list[tuple[list[str] | None, dict[str, np.ndarray]]] = []

    def get_inputs(self) -> list[_FakeTensorMeta]:
        return [_FakeTensorMeta(self._input_name)]

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        self.calls.append((output_names, {k: v.copy() for k, v in input_feed.items()}))
        return self._outputs


def _build_empty_scrfd_outputs(
    input_size: tuple[int, int] = (640, 640),
    strides: tuple[int, ...] = (8, 16, 32),
    num_anchors: int = 2,
    batched_3d: bool = False,
    interleaved: bool = False,
) -> list[np.ndarray]:
    input_w, input_h = input_size
    scores: list[np.ndarray] = []
    bboxes: list[np.ndarray] = []
    kps: list[np.ndarray] = []
    for stride in strides:
        n = (input_h // stride) * (input_w // stride) * num_anchors
        s = np.zeros((n, 1), dtype=np.float32)
        b = np.zeros((n, 4), dtype=np.float32)
        k = np.zeros((n, 10), dtype=np.float32)
        if batched_3d:
            s, b, k = s[np.newaxis, ...], b[np.newaxis, ...], k[np.newaxis, ...]
        scores.append(s)
        bboxes.append(b)
        kps.append(k)

    if interleaved:
        out: list[np.ndarray] = []
        for s, b, k in zip(scores, bboxes, kps, strict=True):
            out.extend([s, b, k])
        return out
    return [*scores, *bboxes, *kps]


def _set_anchor_detection(
    outputs: list[np.ndarray],
    stride_idx: int,
    anchor_row: int,
    score: float,
    bbox_dist_px: tuple[float, float, float, float],
    kps_dist_px: np.ndarray,
    strides: tuple[int, ...] = (8, 16, 32),
    interleaved: bool = False,
) -> None:
    stride = float(strides[stride_idx])
    if interleaved:
        s_arr, b_arr, k_arr = (
            outputs[stride_idx * 3],
            outputs[stride_idx * 3 + 1],
            outputs[stride_idx * 3 + 2],
        )
    else:
        s_arr = outputs[stride_idx]
        b_arr = outputs[len(strides) + stride_idx]
        k_arr = outputs[2 * len(strides) + stride_idx]

    if s_arr.ndim == 3:
        s_arr[0, anchor_row, 0] = score
        b_arr[0, anchor_row, :] = np.asarray(bbox_dist_px, dtype=np.float32) / stride
        k_arr[0, anchor_row, :] = np.asarray(kps_dist_px, dtype=np.float32).reshape(10) / stride
    else:
        s_arr[anchor_row, 0] = score
        b_arr[anchor_row, :] = np.asarray(bbox_dist_px, dtype=np.float32) / stride
        k_arr[anchor_row, :] = np.asarray(kps_dist_px, dtype=np.float32).reshape(10) / stride


def _transform_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homog = np.concatenate([points, np.ones((points.shape[0], 1), dtype=points.dtype)], axis=1)
    return homog @ matrix.T


# ---------------------------------------------------------------------------
# Alignment tests
# ---------------------------------------------------------------------------


def test_umeyama_alignment_recovers_similarity_transform_subpixel() -> None:
    dst = align_mod.ARCFACE_DST_LANDMARKS_112.astype(np.float64)
    angle = math.radians(23.5)
    scale = 1.75
    rot = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
        dtype=np.float64,
    )
    translation = np.array([140.0, 95.0], dtype=np.float64)
    src = (dst @ (scale * rot).T) + translation

    matrix = align_mod.estimate_alignment_matrix(src)
    mapped = _transform_points(src, matrix)
    max_err = float(np.max(np.linalg.norm(mapped - dst, axis=1)))
    assert max_err < 1e-4

    # Check proper similarity (no reflection, uniform scale).
    linear = matrix[:, :2]
    assert float(np.linalg.det(linear)) > 0.0
    col0_norm = float(np.linalg.norm(linear[:, 0]))
    col1_norm = float(np.linalg.norm(linear[:, 1]))
    assert col0_norm == pytest.approx(1.0 / scale, rel=1e-6)
    assert col1_norm == pytest.approx(1.0 / scale, rel=1e-6)
    assert float(np.dot(linear[:, 0], linear[:, 1])) == pytest.approx(0.0, abs=1e-6)


def test_align_face_112_is_deterministic_and_warps_landmark_colors() -> None:
    dst = align_mod.ARCFACE_DST_LANDMARKS_112.astype(np.float64)
    src = dst * 2.0 + np.array([40.0, 60.0], dtype=np.float64)
    image = np.zeros((320, 320, 3), dtype=np.uint8)
    colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
    ]
    for (x, y), color in zip(src, colors, strict=True):
        ix, iy = int(round(x)), int(round(y))
        image[iy - 3 : iy + 4, ix - 3 : ix + 4] = color

    crop1 = align_mod.align_face_112(image, src)
    crop2 = align_mod.align_face_112(image, src)
    assert crop1.shape == (112, 112, 3)
    assert crop1.dtype == np.uint8
    assert crop1.flags["C_CONTIGUOUS"]
    assert np.array_equal(crop1, crop2)

    for (dx, dy), expected in zip(dst, colors, strict=True):
        pixel = tuple(int(v) for v in crop1[int(round(dy)), int(round(dx))])
        assert pixel == expected


@pytest.mark.parametrize(
    ("image", "landmarks"),
    [
        (np.zeros((100, 100), dtype=np.uint8), align_mod.ARCFACE_DST_LANDMARKS_112),
        (np.zeros((100, 100, 4), dtype=np.uint8), align_mod.ARCFACE_DST_LANDMARKS_112),
        (np.zeros((0, 100, 3), dtype=np.uint8), align_mod.ARCFACE_DST_LANDMARKS_112),
        (np.zeros((100, 100, 3), dtype=np.float32), align_mod.ARCFACE_DST_LANDMARKS_112),
        (np.zeros((100, 100, 3), dtype=np.uint8), np.zeros((4, 2), dtype=np.float32)),
        (np.zeros((100, 100, 3), dtype=np.uint8), np.zeros((5, 3), dtype=np.float32)),
        (
            np.zeros((100, 100, 3), dtype=np.uint8),
            np.full((5, 2), 50.0, dtype=np.float32),  # coincident
        ),
        (
            np.zeros((100, 100, 3), dtype=np.uint8),
            np.array([[10, 10], [20, 10], [30, 10], [40, 10], [50, 10]], dtype=np.float32),
        ),
        (
            np.zeros((100, 100, 3), dtype=np.uint8),
            np.array(
                [[10, 10], [50, 10], [30, 30], [15, 50], [float("nan"), 50]],
                dtype=np.float32,
            ),
        ),
    ],
)
def test_align_face_112_rejects_invalid_and_degenerate_inputs(
    image: np.ndarray,
    landmarks: np.ndarray,
) -> None:
    with pytest.raises(ValueError):
        align_mod.align_face_112(image, landmarks)


# ---------------------------------------------------------------------------
# SCRFD detector helpers & decoding tests
# ---------------------------------------------------------------------------


def test_letterbox_resize_preserves_aspect_ratio() -> None:
    landscape = np.full((400, 800, 3), 200, dtype=np.uint8)
    canvas, sx, sy = det_mod._letterbox_resize(landscape, (640, 640))
    assert canvas.shape == (640, 640, 3)
    assert sx == pytest.approx(0.8, abs=1e-6)
    assert sy == pytest.approx(0.8, abs=1e-6)
    assert np.all(canvas[:320, :640] == 200)
    assert np.all(canvas[320:, :] == 0)

    portrait = np.full((800, 400, 3), 120, dtype=np.uint8)
    canvas_p, sx_p, sy_p = det_mod._letterbox_resize(portrait, (640, 640))
    assert canvas_p.shape == (640, 640, 3)
    assert sx_p == pytest.approx(0.8, abs=1e-6)
    assert sy_p == pytest.approx(0.8, abs=1e-6)
    assert np.all(canvas_p[:640, :320] == 120)
    assert np.all(canvas_p[:, 320:] == 0)


def test_distance2bbox_and_distance2kps() -> None:
    points = np.array([[100.0, 120.0]], dtype=np.float32)
    bbox_dist = np.array([[20.0, 30.0, 40.0, 50.0]], dtype=np.float32)
    boxes = det_mod.distance2bbox(points, bbox_dist)
    assert np.allclose(boxes, [[80.0, 90.0, 140.0, 170.0]])

    clipped = det_mod.distance2bbox(points, bbox_dist, max_shape=(150, 130))
    assert np.allclose(clipped, [[80.0, 90.0, 130.0, 150.0]])

    kps_dist = np.array([[-10, -10, 10, -10, 0, 5, -8, 15, 8, 15]], dtype=np.float32)
    kps = det_mod.distance2kps(points, kps_dist)
    assert kps.shape == (1, 10)
    assert np.allclose(kps[0, :4], [90.0, 110.0, 110.0, 110.0])


def test_nms_filters_overlapping_and_keeps_distinct_sorted() -> None:
    boxes = np.array(
        [
            [10.0, 10.0, 110.0, 110.0],  # high score
            [15.0, 15.0, 115.0, 115.0],  # overlaps heavily with 0 -> suppressed
            [200.0, 200.0, 300.0, 300.0],  # separate box -> kept
        ],
        dtype=np.float32,
    )
    scores = np.array([0.85, 0.60, 0.95], dtype=np.float32)
    kept = det_mod.nms(boxes, scores, iou_thresh=0.4)
    assert kept == [2, 0]
    empty_boxes = np.zeros((0, 4), dtype=np.float32)
    empty_scores = np.zeros((0,), dtype=np.float32)
    assert det_mod.nms(empty_boxes, empty_scores, 0.4) == []


@pytest.mark.parametrize(
    ("batched_3d", "interleaved"),
    [(False, False), (True, False), (True, True)],
)
def test_decode_scrfd_outputs_2d_3d_interleaved_and_rescaling(
    batched_3d: bool,
    interleaved: bool,
) -> None:
    # Original image 800x400 (H=400, W=800), letterbox scale = 0.8 -> canvas 640x320.
    outputs = _build_empty_scrfd_outputs(batched_3d=batched_3d, interleaved=interleaved)
    strides = (8, 16, 32)

    # Stride 8, row=10, col=20 -> center (160, 80) in canvas = (200, 100) in original image.
    row_s8 = (10 * 80 + 20) * 2
    kps_s8 = np.array([[-16, -16], [16, -16], [0, 0], [-12, 16], [12, 16]], dtype=np.float32)
    _set_anchor_detection(
        outputs,
        stride_idx=0,
        anchor_row=row_s8,
        score=0.92,
        bbox_dist_px=(40.0, 40.0, 60.0, 40.0),
        kps_dist_px=kps_s8,
        strides=strides,
        interleaved=interleaved,
    )
    # Duplicate lower-score detection on second anchor at same location -> suppressed by NMS.
    _set_anchor_detection(
        outputs,
        stride_idx=0,
        anchor_row=row_s8 + 1,
        score=0.70,
        bbox_dist_px=(40.0, 40.0, 60.0, 40.0),
        kps_dist_px=kps_s8,
        strides=strides,
        interleaved=interleaved,
    )
    # Below-threshold detection on stride 16 -> filtered out.
    _set_anchor_detection(
        outputs,
        stride_idx=1,
        anchor_row=50,
        score=0.45,
        bbox_dist_px=(30.0, 30.0, 30.0, 30.0),
        kps_dist_px=kps_s8,
        strides=strides,
        interleaved=interleaved,
    )
    # Second distinct face on stride 32, row=5, col=12 -> center (384, 160) = (480, 200) orig.
    row_s32 = (5 * 20 + 12) * 2 + 1
    _set_anchor_detection(
        outputs,
        stride_idx=2,
        anchor_row=row_s32,
        score=0.98,
        bbox_dist_px=(64.0, 80.0, 64.0, 80.0),
        kps_dist_px=kps_s8,
        strides=strides,
        interleaved=interleaved,
    )

    faces = det_mod.decode_scrfd_outputs(
        outputs=outputs,
        orig_size=(400, 800),
        scale_x=0.8,
        scale_y=0.8,
        input_size=(640, 640),
        score_thresh=0.5,
        nms_thresh=0.4,
    )

    assert len(faces) == 2
    # Sorted descending by score.
    assert faces[0].score == pytest.approx(0.98, abs=1e-6)
    assert faces[1].score == pytest.approx(0.92, abs=1e-6)

    # First face rescaled: (384 +- 64, 160 +- 80) / 0.8 = (400, 100, 560, 300).
    assert np.allclose(faces[0].bbox, (400.0, 100.0, 560.0, 300.0), atol=1e-4)
    assert faces[0].face_size_px == pytest.approx(160.0, abs=1e-4)

    # Second face rescaled: (160 - 40, 80 - 40, 160 + 60, 80 + 40) / 0.8 = (150, 50, 275, 150).
    assert np.allclose(faces[1].bbox, (150.0, 50.0, 275.0, 150.0), atol=1e-4)
    assert faces[1].face_size_px == pytest.approx(100.0, abs=1e-4)
    assert faces[1].landmarks_5.shape == (5, 2)
    assert faces[1].landmarks_5.dtype == np.float32
    expected_kps = (np.array([160.0, 80.0], dtype=np.float32) + kps_s8) / 0.8
    assert np.allclose(faces[1].landmarks_5, expected_kps, atol=1e-4)


def test_decode_scrfd_outputs_rejects_wrong_output_count() -> None:
    with pytest.raises(ValueError, match="Expected 9 SCRFD outputs"):
        det_mod.decode_scrfd_outputs(
            outputs=[np.zeros((10, 1), dtype=np.float32)],
            orig_size=(640, 640),
            scale_x=1.0,
            scale_y=1.0,
        )


def test_scrfd_detector_preprocess_and_protocol() -> None:
    outputs = _build_empty_scrfd_outputs()
    fake_session = _FakeOnnxSession(outputs)
    detector = det_mod.SCRFDDetector(onnx_path=Path("dummy.onnx"), session=fake_session)
    assert isinstance(detector, FaceDetector)

    image = np.zeros((320, 640, 3), dtype=np.uint8)
    image[:, :, 0] = 255  # R
    image[:, :, 1] = 127  # G
    image[:, :, 2] = 0  # B
    faces = detector.detect(image)
    assert faces == []

    # 0 faces on pass 1 triggers a single padded retry (2 total session calls).
    assert len(fake_session.calls) == 2
    _, feed = fake_session.calls[0]
    blob = feed["input.1"]
    assert blob.shape == (1, 3, 640, 640)
    assert blob.dtype == np.float32
    # Top-left active area preserves RGB order normalized by (x - 127.5) / 128.0.
    assert blob[0, 0, 10, 10] == pytest.approx((255.0 - 127.5) / 128.0, abs=1e-5)
    assert blob[0, 1, 10, 10] == pytest.approx((127.0 - 127.5) / 128.0, abs=1e-5)
    assert blob[0, 2, 10, 10] == pytest.approx((0.0 - 127.5) / 128.0, abs=1e-5)
    # Zero-padded bottom region becomes (0 - 127.5) / 128.0.
    assert blob[0, 0, 500, 10] == pytest.approx((0.0 - 127.5) / 128.0, abs=1e-5)


def test_scrfd_detector_padded_retry_unpads_coordinates_and_skips_when_found() -> None:
    empty_out = _build_empty_scrfd_outputs()
    padded_out = _build_empty_scrfd_outputs()
    # Original image 400x400, pad_retry_ratio=0.25 -> pad=100 -> padded 600x600.
    # Stride 32 row=10, col=10 -> center (320, 320) in 640x640 canvas.
    # Scale = 640/600, so padded coords = (300, 300), orig coords = (200, 200).
    row_s32 = (10 * 20 + 10) * 2
    kps_dist = np.array([[-16, -16], [16, -16], [0, 0], [-12, 16], [12, 16]], dtype=np.float32)
    _set_anchor_detection(
        padded_out,
        stride_idx=2,
        anchor_row=row_s32,
        score=0.95,
        bbox_dist_px=(64.0, 64.0, 64.0, 64.0),
        kps_dist_px=kps_dist,
    )

    class _SequenceSession:
        def __init__(self, seq: list[list[np.ndarray]]) -> None:
            self._seq = seq
            self.calls = 0

        def get_inputs(self) -> list[_FakeTensorMeta]:
            return [_FakeTensorMeta("input.1")]

        def run(self, output_names, input_feed) -> list[np.ndarray]:
            out = self._seq[self.calls]
            self.calls += 1
            return out

    seq_sess = _SequenceSession([empty_out, padded_out])
    det = det_mod.SCRFDDetector(onnx_path=Path("dummy.onnx"), session=seq_sess)
    faces = det.detect(np.zeros((400, 400, 3), dtype=np.uint8))
    assert seq_sess.calls == 2
    assert len(faces) == 1
    assert np.allclose(faces[0].bbox, (140.0, 140.0, 260.0, 260.0), atol=1.0)
    assert np.allclose(faces[0].landmarks_5[2], (200.0, 200.0), atol=1.0)

    # When face is detected on pass 1, retry must not run.
    seq_sess_hit = _SequenceSession([padded_out, empty_out])
    det_hit = det_mod.SCRFDDetector(onnx_path=Path("dummy.onnx"), session=seq_sess_hit)
    assert len(det_hit.detect(np.zeros((400, 400, 3), dtype=np.uint8))) == 1
    assert seq_sess_hit.calls == 1


def test_align_face_112_antialias_downscale_on_large_noisy_image() -> None:
    import cv2

    dst = align_mod.ARCFACE_DST_LANDMARKS_112.astype(np.float64)
    # Build smooth 250x250 gradient image, upscale 10x to 2500x2500, and add heavy noise.
    ys, xs = np.mgrid[:250, :250]
    base = np.stack(
        [
            np.clip(xs, 0, 255),
            np.clip(ys, 0, 255),
            np.clip((xs + ys) // 2, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    big = cv2.resize(base, (2500, 2500), interpolation=cv2.INTER_CUBIC)
    rng = np.random.default_rng(123)
    noisy_big = np.clip(big.astype(np.float32) + rng.normal(0, 35, big.shape), 0, 255).astype(
        np.uint8
    )

    lm_small = dst * 1.5 + np.array([40.0, 40.0], dtype=np.float64)
    lm_big = lm_small * 10.0

    ref_crop = align_mod.align_face_112(base, lm_small)
    aligned_big = align_mod.align_face_112(noisy_big, lm_big)
    mae = float(np.mean(np.abs(aligned_big.astype(np.float32) - ref_crop.astype(np.float32))))
    assert mae < 10.0


def test_align_face_112_pre_downscale_preserves_subpixel_alignment() -> None:
    dst = align_mod.ARCFACE_DST_LANDMARKS_112.astype(np.float64)
    # Exact analytic linear gradient on both 250x250 and 2500x2500 grids (pixel-center aligned).
    ys_s, xs_s = np.mgrid[:250, :250]
    small = np.stack(
        [
            np.rint(np.clip((xs_s + 0.5) / 250.0 * 255.0, 0, 255)),
            np.rint(np.clip((ys_s + 0.5) / 250.0 * 255.0, 0, 255)),
            np.rint(np.clip(((xs_s + 0.5) + (ys_s + 0.5)) / 500.0 * 255.0, 0, 255)),
        ],
        axis=-1,
    ).astype(np.uint8)
    ys_b, xs_b = np.mgrid[:2500, :2500]
    big = np.stack(
        [
            np.rint(np.clip((xs_b + 0.5) / 2500.0 * 255.0, 0, 255)),
            np.rint(np.clip((ys_b + 0.5) / 2500.0 * 255.0, 0, 255)),
            np.rint(np.clip(((xs_b + 0.5) + (ys_b + 0.5)) / 5000.0 * 255.0, 0, 255)),
        ],
        axis=-1,
    ).astype(np.uint8)

    lm_small = dst * 1.5 + np.array([40.0, 40.0], dtype=np.float64)
    lm_big = (lm_small + 0.5) * 10.0 - 0.5

    ref_crop = align_mod.align_face_112(small, lm_small)
    aligned_big = align_mod.align_face_112(big, lm_big)
    mae = float(np.mean(np.abs(aligned_big.astype(np.float32) - ref_crop.astype(np.float32))))
    assert mae < 1.0


def test_scrfd_detector_padded_retry_overlap_filter_and_unclipped_landmarks() -> None:
    from face_roots.types import DetectedFace

    empty_det = det_mod.SCRFDDetector(onnx_path=Path("dummy.onnx"), session=_FakeOnnxSession([]))

    class _StubDetector(det_mod.SCRFDDetector):
        def __init__(self, responses: list[list[DetectedFace]]) -> None:
            self._responses = responses
            self._idx = 0
            self.pad_retry_ratio = 0.25

        def _detect_once(self, image_rgb: np.ndarray) -> list[DetectedFace]:
            res = self._responses[self._idx]
            self._idx += 1
            return res

    # Orig 200x200 -> pad=50 -> padded 300x300.
    # Box 1 (mostly inside left padding: x in [0, 80] => only [50, 80] = 37.5% inside) -> dropped.
    mostly_pad = DetectedFace(
        bbox=(0.0, 80.0, 80.0, 180.0),
        score=0.99,
        landmarks_5=np.array(
            [[20.0, 110.0], [60.0, 110.0], [40.0, 130.0], [25.0, 155.0], [55.0, 155.0]],
            dtype=np.float32,
        ),
        face_size_px=80.0,
    )
    # Box 2 (straddling left border: x in [40, 140] => [50, 140] = 90% inside) -> kept,
    # bbox clipped to x1=0.0, landmark at x=45 stays unclipped at -5.0.
    straddle = DetectedFace(
        bbox=(40.0, 80.0, 140.0, 180.0),
        score=0.91,
        landmarks_5=np.array(
            [[45.0, 110.0], [110.0, 110.0], [80.0, 130.0], [55.0, 155.0], [105.0, 155.0]],
            dtype=np.float32,
        ),
        face_size_px=100.0,
    )

    assert empty_det.pad_retry_ratio == 0.25
    det = _StubDetector([[], [mostly_pad, straddle]])
    faces = det.detect(np.zeros((200, 200, 3), dtype=np.uint8))
    assert len(faces) == 1
    assert faces[0].bbox == pytest.approx((0.0, 30.0, 90.0, 130.0))
    assert faces[0].face_size_px == pytest.approx(90.0)
    assert faces[0].landmarks_5[0, 0] == pytest.approx(-5.0)
    assert faces[0].landmarks_5[1, 0] == pytest.approx(60.0)


def test_scrfd_detector_uses_cpu_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    onnx_file = tmp_path / "det.onnx"
    onnx_file.write_bytes(b"fake-onnx")
    recorded: dict[str, Any] = {}

    def fake_session_ctor(path: str, providers: list[str] | None = None) -> _FakeOnnxSession:
        recorded["path"] = path
        recorded["providers"] = providers
        return _FakeOnnxSession(_build_empty_scrfd_outputs())

    import onnxruntime as ort

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(ort, "InferenceSession", fake_session_ctor)
    detector = det_mod.SCRFDDetector(onnx_path=onnx_file)
    assert recorded["path"] == str(onnx_file)
    assert recorded["providers"] == ["CPUExecutionProvider"]
    assert detector.detect(np.zeros((640, 640, 3), dtype=np.uint8)) == []


def test_ort_provider_selection_and_cuda_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    import onnxruntime as ort

    from face_roots.models import _ort as ort_mod
    from face_roots.models._ort import create_onnx_session, select_onnx_providers

    monkeypatch.setattr(
        ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    assert select_onnx_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    calls: list[list[str] | None] = []
    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"fake-onnx")

    def failing_cuda_ctor(path: str, providers: list[str] | None = None) -> _FakeOnnxSession:
        calls.append(providers)
        if providers and "CUDAExecutionProvider" in providers:
            raise RuntimeError("CUDA driver unavailable")
        return _FakeOnnxSession([])

    monkeypatch.setattr(ort, "InferenceSession", failing_cuda_ctor)
    with caplog.at_level(logging.INFO, logger=ort_mod.__name__):
        create_onnx_session(onnx_file)
    assert calls == [
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]
    assert any("providers=['CPUExecutionProvider']" in r.message for r in caplog.records)

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert select_onnx_providers() == ["CPUExecutionProvider"]


# ---------------------------------------------------------------------------
# OnnxFaceEmbedder tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("channel_order", ["rgb", "bgr"])
def test_onnx_face_embedder_channel_order_normalization_and_l2(
    channel_order: str,
) -> None:
    rng = np.random.default_rng(7)
    raw_vec = (rng.standard_normal((1, EMBEDDING_DIM)) * 7.5).astype(np.float32)
    fake_session = _FakeOnnxSession([raw_vec])
    embedder = emb_mod.OnnxFaceEmbedder(
        model_id="auraface_v1",
        onnx_path=Path("dummy.onnx"),
        input_channel_order=channel_order,  # type: ignore[arg-type]
        session=fake_session,
    )
    assert isinstance(embedder, FaceEmbedder)
    assert embedder.model_id == "auraface_v1"

    crop = np.zeros((112, 112, 3), dtype=np.uint8)
    crop[:, :, 0] = 255  # R
    crop[:, :, 1] = 128  # G
    crop[:, :, 2] = 0  # B
    original_copy = crop.copy()

    vec = embedder.embed(crop)
    assert np.array_equal(crop, original_copy)  # input not mutated
    assert vec.shape == (EMBEDDING_DIM,)
    assert vec.dtype == np.float32
    assert np.all(np.isfinite(vec))
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-6)

    _, feed = fake_session.calls[0]
    blob = feed["input.1"]
    assert blob.shape == (1, 3, 112, 112)
    assert blob.dtype == np.float32
    r_norm = (255.0 - 127.5) / 127.5
    g_norm = (128.0 - 127.5) / 127.5
    b_norm = (0.0 - 127.5) / 127.5
    if channel_order == "rgb":
        assert blob[0, 0, 0, 0] == pytest.approx(r_norm, abs=1e-5)
        assert blob[0, 1, 0, 0] == pytest.approx(g_norm, abs=1e-5)
        assert blob[0, 2, 0, 0] == pytest.approx(b_norm, abs=1e-5)
    else:
        assert blob[0, 0, 0, 0] == pytest.approx(b_norm, abs=1e-5)
        assert blob[0, 1, 0, 0] == pytest.approx(g_norm, abs=1e-5)
        assert blob[0, 2, 0, 0] == pytest.approx(r_norm, abs=1e-5)


@pytest.mark.parametrize(
    "bad_output",
    [
        np.zeros((1, EMBEDDING_DIM), dtype=np.float32),
        np.full((1, EMBEDDING_DIM), np.nan, dtype=np.float32),
        np.ones((1, 128), dtype=np.float32),
    ],
)
def test_onnx_face_embedder_rejects_bad_outputs(bad_output: np.ndarray) -> None:
    embedder = emb_mod.OnnxFaceEmbedder(
        model_id="auraface_v1",
        onnx_path=Path("dummy.onnx"),
        session=_FakeOnnxSession([bad_output]),
    )
    with pytest.raises(ValueError):
        embedder.embed(np.zeros((112, 112, 3), dtype=np.uint8))


def test_onnx_face_embedder_rejects_invalid_inputs() -> None:
    embedder = emb_mod.OnnxFaceEmbedder(
        model_id="auraface_v1",
        onnx_path=Path("dummy.onnx"),
        session=_FakeOnnxSession([np.ones((1, EMBEDDING_DIM), dtype=np.float32)]),
    )
    with pytest.raises(ValueError):
        embedder.embed(np.zeros((110, 112, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        embedder.embed(np.zeros((112, 112, 3), dtype=np.float32))


def test_onnx_face_embedder_uses_cpu_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    onnx_file = tmp_path / "emb.onnx"
    onnx_file.write_bytes(b"fake-onnx")
    recorded: dict[str, Any] = {}

    def fake_session_ctor(path: str, providers: list[str] | None = None) -> _FakeOnnxSession:
        recorded["path"] = path
        recorded["providers"] = providers
        return _FakeOnnxSession([np.ones((1, EMBEDDING_DIM), dtype=np.float32)])

    import onnxruntime as ort

    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(ort, "InferenceSession", fake_session_ctor)
    embedder = emb_mod.OnnxFaceEmbedder(model_id="buffalo_l", onnx_path=onnx_file)
    assert recorded["path"] == str(onnx_file)
    assert recorded["providers"] == ["CPUExecutionProvider"]
    assert embedder.embed(np.zeros((112, 112, 3), dtype=np.uint8)).shape == (EMBEDDING_DIM,)


# ---------------------------------------------------------------------------
# Registry & prefetch tests
# ---------------------------------------------------------------------------


def test_ensure_model_files_cache_hit_skips_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = MODEL_SPECS["auraface_v1"]
    model_dir = tmp_path / spec.model_id
    model_dir.mkdir(parents=True)
    det = model_dir / spec.detector_filename
    emb = model_dir / spec.embedder_filename
    det.write_bytes(b"det")
    emb.write_bytes(b"emb")

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Download helper must not be called on cache hit")

    monkeypatch.setattr(reg_mod, "_ensure_hf_file", fail_if_called)
    assert reg_mod.ensure_model_files("auraface_v1", cache_dir=tmp_path) == (det, emb)


def test_ensure_model_files_auraface_hf_download_and_subfolder_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import huggingface_hub
    from huggingface_hub.utils import EntryNotFoundError

    calls: list[tuple[str, str]] = []

    def fake_download(repo_id: str, filename: str, local_dir: str) -> str:
        calls.append((repo_id, filename))
        if filename == "glintr100.onnx":
            raise EntryNotFoundError("not at root")
        out_path = Path(local_dir) / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(f"weights:{filename}".encode())
        return str(out_path)

    def fake_list_repo_files(repo_id: str) -> list[str]:
        assert repo_id == "fal/AuraFace-v1"
        return ["README.md", "models/glintr100.onnx"]

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(huggingface_hub, "list_repo_files", fake_list_repo_files)

    det_path, emb_path = reg_mod.ensure_model_files("auraface_v1", cache_dir=tmp_path)
    assert det_path == tmp_path / "auraface_v1" / "scrfd_10g_bnkps.onnx"
    assert emb_path == tmp_path / "auraface_v1" / "glintr100.onnx"
    assert det_path.read_bytes() == b"weights:scrfd_10g_bnkps.onnx"
    assert emb_path.read_bytes() == b"weights:models/glintr100.onnx"
    assert ("fal/AuraFace-v1", "models/glintr100.onnx") in calls


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_ensure_model_files_buffalo_zip_extracts_only_required_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _make_zip_bytes(
        {
            "det_10g.onnx": b"det-bytes",
            "nested/w600k_r50.onnx": b"emb-bytes",
            "genderage.onnx": b"ignored-bytes",
        }
    )

    class _FakeResponse(io.BytesIO):
        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    monkeypatch.setattr(urllib.request, "urlopen", lambda url: _FakeResponse(payload))

    det_path, emb_path = reg_mod.ensure_model_files("buffalo_l", cache_dir=tmp_path)
    assert det_path == tmp_path / "buffalo_l" / "det_10g.onnx"
    assert emb_path == tmp_path / "buffalo_l" / "w600k_r50.onnx"
    assert det_path.read_bytes() == b"det-bytes"
    assert emb_path.read_bytes() == b"emb-bytes"
    # Ignored file not extracted and zip removed.
    extracted_names = sorted(p.name for p in (tmp_path / "buffalo_l").iterdir())
    assert extracted_names == ["det_10g.onnx", "w600k_r50.onnx"]


def test_ensure_model_files_buffalo_rejects_zip_slip_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _make_zip_bytes({"../../evil.onnx": b"bad", "det_10g.onnx": b"ok"})

    class _FakeResponse(io.BytesIO):
        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    monkeypatch.setattr(urllib.request, "urlopen", lambda url: _FakeResponse(payload))

    with pytest.raises(ValueError, match="Unsafe path in zip archive"):
        reg_mod.ensure_model_files("buffalo_l", cache_dir=tmp_path)

    # Ensure temporary zip is deleted even on failure.
    assert list((tmp_path / "buffalo_l").glob("*.zip")) == []


def test_ensure_model_files_unknown_model_raises_key_error(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="Unknown model_id"):
        reg_mod.ensure_model_files("does_not_exist", cache_dir=tmp_path)


def test_prefetch_models_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fake_ensure(model_id: str, cache_dir: Path) -> tuple[Path, Path]:
        d = cache_dir / model_id
        d.mkdir(parents=True, exist_ok=True)
        det = d / "det.onnx"
        emb = d / "emb.onnx"
        det.write_bytes(b"1234")
        emb.write_bytes(b"5678")
        return det, emb

    monkeypatch.setattr(prefetch_models, "ensure_model_files", fake_ensure)
    exit_code = prefetch_models.main(["--model", "auraface_v1", "--cache-dir", str(tmp_path)])
    assert exit_code == 0
    assert "[auraface_v1] Ready:" in capsys.readouterr().out

    def fail_ensure(model_id: str, cache_dir: Path) -> tuple[Path, Path]:
        raise RuntimeError("network down")

    monkeypatch.setattr(prefetch_models, "ensure_model_files", fail_ensure)
    assert prefetch_models.main(["--model", "buffalo_l", "--cache-dir", str(tmp_path)]) == 1
    assert "ERROR:" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Import hygiene
# ---------------------------------------------------------------------------


def test_zero_insightface_or_torch_imports_in_owned_modules() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    files = [
        *sorted((repo_root / "src" / "face_roots" / "models").glob("*.py")),
        repo_root / "scripts" / "prefetch_models.py",
    ]
    forbidden = {"insightface", "torch", "torchvision", "torchaudio"}
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{path}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert node.module.split(".")[0] not in forbidden, f"{path}: {node.module}"
