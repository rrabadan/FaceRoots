"""Offline smoke tests for the Gradio PoC UI (no model weights or network required)."""

from __future__ import annotations

import io
from pathlib import Path

import gradio as gr
import numpy as np
import pytest
from PIL import Image

from app.gradio_app import (
    BADGE_BALANCED,
    BADGE_LOW_MATCH,
    build_app,
    decode_image_to_rgb,
    format_license_badge,
    run_comparison,
)
from familiar_faces.config import DEFAULT_MODEL_ID, EMBEDDING_DIM
from familiar_faces.pipeline import FamilySimilarityPipeline
from familiar_faces.scoring.metrics import l2_normalize
from familiar_faces.types import CalibrationProfile, QualityWarning
from tests.conftest import FakeDetector, FakeEmbedder, make_face, make_tagged_rgb


def _basis_vec(index: int) -> np.ndarray:
    vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _png_bytes(tag: int, width: int = 256, height: int = 256) -> bytes:
    """Encode a uniform tagged RGB image as in-memory PNG bytes."""
    buf = io.BytesIO()
    Image.fromarray(make_tagged_rgb(tag, width=width, height=height), mode="RGB").save(
        buf, format="PNG"
    )
    return buf.getvalue()


def _make_profile(model_id: str = DEFAULT_MODEL_ID) -> CalibrationProfile:
    return CalibrationProfile(
        model_id=model_id,
        mu_unrel=0.0,
        sigma_unrel=0.1,
        logistic_midpoint_z=3.0,
        logistic_slope=0.85,
        softmax_temperature=1.0,
        balanced_delta_z=0.5,
        low_match_min_z=1.5,
        num_pairs=1000,
    )


def _make_factory(
    vectors_by_tag: dict[int, np.ndarray],
    detector: FakeDetector | None = None,
    calls: list[str] | None = None,
):
    cache: dict[str, FamilySimilarityPipeline] = {}

    def factory(model_id: str) -> FamilySimilarityPipeline:
        if calls is not None:
            calls.append(model_id)
        if model_id not in cache:
            cache[model_id] = FamilySimilarityPipeline(
                detector=detector if detector is not None else FakeDetector(),
                embedder=FakeEmbedder(vectors_by_tag=vectors_by_tag, model_id=model_id),
                calibration=_make_profile(model_id=model_id),
            )
        return cache[model_id]

    return factory


def test_build_app_succeeds_offline_without_invoking_factory() -> None:
    calls: list[str] = []

    def never_called_factory(model_id: str) -> FamilySimilarityPipeline:
        calls.append(model_id)
        raise AssertionError("pipeline_factory must not run inside build_app()")

    app = build_app(pipeline_factory=never_called_factory)
    assert isinstance(app, gr.Blocks)
    assert calls == []

    # Advanced / Debug accordion must be collapsed by default.
    accordions = [c for c in app.blocks.values() if isinstance(c, gr.Accordion)]
    debug_accordions = [a for a in accordions if a.label == "Advanced / Debug"]
    assert len(debug_accordions) == 1
    assert debug_accordions[0].open is False


def test_build_app_compare_handler_wiring() -> None:
    mom = _basis_vec(0)
    dad = _basis_vec(1)
    kid = l2_normalize(0.9 * mom + 0.1 * dad)
    factory = _make_factory({10: mom, 20: dad, 30: kid})
    app = build_app(pipeline_factory=factory)

    compare_dep = next(
        dep for dep in app.fns.values() if dep.fn.__name__ == "_handle_compare"
    )
    rel_names = ["Mom", "Dad", "Grandparent", "Aunt", "Uncle", "Relative 6"]
    rel_files = [[_png_bytes(10)], [_png_bytes(20)], None, None, None, None]
    child_names = ["Child 1", "Child 2", "Child 3", "Child 4"]
    child_files = [[_png_bytes(30)], None, None, None]

    status, results_html, warnings_html, gallery, debug_md = compare_dep.fn(
        "auraface_v1",
        2,
        1,
        *rel_names,
        *rel_files,
        *child_names,
        *child_files,
    )
    assert "AuraFace" in status
    assert "Closest match: Mom" in results_html
    assert warnings_html == ""
    assert len(gallery) == 3
    assert "mu_unrel" in debug_md


def test_license_badge_switches_between_models() -> None:
    aura_html = format_license_badge("auraface_v1")
    assert "Apache-2.0" in aura_html
    assert "Commercial-safe" in aura_html

    buffalo_html = format_license_badge("buffalo_l")
    assert "Non-commercial research" in buffalo_html

    unknown_html = format_license_badge("does_not_exist")
    assert "Unknown model" in unknown_html


def test_decode_image_to_rgb_handles_bytes_pil_and_corrupt_input() -> None:
    raw = _png_bytes(77, width=128, height=128)
    decoded = decode_image_to_rgb(raw)
    assert decoded.shape == (128, 128, 3)
    assert decoded.dtype == np.uint8
    assert int(decoded[64, 64, 0]) == 77

    pil_img = Image.fromarray(make_tagged_rgb(33, width=64, height=64), mode="RGB")
    decoded_pil = decode_image_to_rgb(pil_img)
    assert decoded_pil.shape == (64, 64, 3)
    assert int(decoded_pil[32, 32, 0]) == 33

    with pytest.raises(ValueError, match="Could not decode image"):
        decode_image_to_rgb(b"not-a-valid-image-payload")


def test_two_parents_one_child_clear_winner_and_gallery_crops() -> None:
    mom = _basis_vec(0)
    dad = _basis_vec(1)
    child = l2_normalize(0.85 * mom + 0.3 * dad)

    factory = _make_factory({10: mom, 20: dad, 30: child})
    status, results_html, warnings_html, gallery, debug_md = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Mom", [_png_bytes(10)]), ("Dad", [_png_bytes(20)])],
        children_input=[("Child 1", [_png_bytes(30)])],
        pipeline_factory=factory,
    )

    assert "auraface_v1" in status.lower() or "AuraFace" in status
    assert "Closest match: Mom" in results_html
    assert BADGE_BALANCED not in results_html
    assert BADGE_LOW_MATCH not in results_html
    assert warnings_html == ""
    assert len(gallery) == 3  # 1 child + 2 parents
    for crop, caption in gallery:
        assert crop.shape == (112, 112, 3)
        assert crop.dtype == np.uint8
        assert isinstance(caption, str) and caption
    assert "mu_unrel" in debug_md
    assert "sigma_unrel" in debug_md
    assert "num_pairs" in debug_md
    assert "1000" in debug_md


def test_three_relatives_two_children_compare_many_and_multi_photo_averaging() -> None:
    mom = _basis_vec(0)
    dad = _basis_vec(1)
    grandma = _basis_vec(2)
    kid_a = l2_normalize(0.9 * mom + 0.1 * dad)
    kid_b = l2_normalize(0.9 * grandma + 0.1 * dad)

    # 5 photos for Mom averaged together + 1 photo each for others.
    factory = _make_factory(
        {
            10: mom,
            11: l2_normalize(0.96 * mom + 0.04 * dad),
            12: l2_normalize(0.95 * mom + 0.05 * grandma),
            13: l2_normalize(0.97 * mom + 0.03 * dad),
            14: l2_normalize(0.98 * mom + 0.02 * grandma),
            20: dad,
            25: grandma,
            40: kid_a,
            41: kid_b,
        }
    )

    status, results_html, warnings_html, gallery, debug_md = run_comparison(
        model_id="auraface_v1",
        relatives_input=[
            ("Mom", [_png_bytes(t) for t in (10, 11, 12, 13, 14)]),
            ("Dad", [_png_bytes(20)]),
            ("Grandma", [_png_bytes(25)]),
        ],
        children_input=[
            ("Alice", [_png_bytes(40)]),
            ("Bob", [_png_bytes(41)]),
        ],
        pipeline_factory=factory,
    )

    assert "2" in status and "3" in status
    assert "Closest match: Mom" in results_html
    assert "Closest match: Grandma" in results_html
    assert warnings_html == ""
    # 2 children (1 each) + Mom (5) + Dad (1) + Grandma (1) = 9 unique crops.
    assert len(gallery) == 9
    assert all(crop.shape == (112, 112, 3) for crop, _ in gallery)
    # Multi-photo averaging reflected in debug photo counts.
    assert "| Mom | Relative | 5 | 5 |" in debug_md
    assert "| Alice | Child | 1 | 1 |" in debug_md
    assert "| Bob | Child | 1 | 1 |" in debug_md


def test_six_photos_triggers_truncation_warning() -> None:
    vec = _basis_vec(0)
    factory = _make_factory({10: vec, 20: _basis_vec(1), 30: vec})
    _, _, warnings_html, gallery, debug_md = run_comparison(
        model_id="auraface_v1",
        relatives_input=[
            ("Mom", [_png_bytes(10) for _ in range(6)]),
            ("Dad", [_png_bytes(20)]),
        ],
        children_input=[("Child", [_png_bytes(30)])],
        pipeline_factory=factory,
    )
    assert "first 5 of 6" in warnings_html
    assert "| Mom | Relative | 5 | 6 |" in debug_md
    assert len(gallery) == 7  # 1 child + 5 Mom + 1 Dad


def test_balanced_and_low_match_badges() -> None:
    shared = _basis_vec(5)
    orth = _basis_vec(6)
    factory = _make_factory({10: shared, 20: shared, 30: orth})

    _, balanced_html, _, _, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Parent A", [_png_bytes(10)]), ("Parent B", [_png_bytes(20)])],
        children_input=[("Child", [_png_bytes(10)])],
        pipeline_factory=factory,
    )
    assert BADGE_BALANCED in balanced_html
    assert BADGE_LOW_MATCH not in balanced_html
    assert "Closest match:" not in balanced_html

    _, low_html, _, _, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Parent A", [_png_bytes(10)]), ("Parent B", [_png_bytes(20)])],
        children_input=[("Child", [_png_bytes(30)])],
        pipeline_factory=factory,
    )
    assert BADGE_LOW_MATCH in low_html
    assert "Closest match:" not in low_html


def test_quality_warnings_surface_no_face_multiple_faces_and_small_face() -> None:
    def handler(img: np.ndarray) -> list:
        tag = int(img[0, 0, 0])
        if tag == 1:
            return []
        if tag == 2:
            return [
                make_face(bbox=(10.0, 10.0, 50.0, 50.0), score=0.9),
                make_face(bbox=(80.0, 80.0, 180.0, 180.0), score=0.95),
            ]
        if tag == 3:
            return [make_face(bbox=(100.0, 100.0, 140.0, 140.0), score=0.9)]
        return [make_face()]

    factory = _make_factory({}, detector=FakeDetector(handler=handler))
    _, results_html, warnings_html, gallery, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[
            ("Parent A", [_png_bytes(1), _png_bytes(2), _png_bytes(3)]),
            ("Parent B", [_png_bytes(4)]),
        ],
        children_input=[("Child", [_png_bytes(5)])],
        pipeline_factory=factory,
    )

    assert "Unable to complete comparison" not in results_html
    assert str(QualityWarning.NO_FACE) in warnings_html
    assert str(QualityWarning.MULTIPLE_FACES) in warnings_html
    assert str(QualityWarning.SMALL_FACE) in warnings_html
    assert len(gallery) == 4  # 1 child + 2 usable Parent A + 1 Parent B


def test_model_switching_invokes_requested_model_id() -> None:
    calls: list[str] = []
    factory = _make_factory({10: _basis_vec(0), 20: _basis_vec(1), 30: _basis_vec(0)}, calls=calls)

    for mid in ("auraface_v1", "buffalo_l"):
        status, _, _, _, debug_md = run_comparison(
            model_id=mid,
            relatives_input=[("Parent A", [_png_bytes(10)]), ("Parent B", [_png_bytes(20)])],
            children_input=[("Child", [_png_bytes(30)])],
            pipeline_factory=factory,
        )
        assert mid in debug_md
        if mid == "auraface_v1":
            assert "AuraFace" in status
        else:
            assert "buffalo_l" in status

    assert calls == ["auraface_v1", "buffalo_l"]


def test_graceful_errors_on_empty_unreadable_and_zero_face_inputs() -> None:
    empty_factory = _make_factory({}, detector=FakeDetector(handler=lambda _: []))

    # Missing children.
    status, results_html, _, gallery, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Parent A", [_png_bytes(10)])],
        children_input=[("Child 1", [])],
        pipeline_factory=empty_factory,
    )
    assert "Error" in status
    assert "at least 1 child" in results_html
    assert gallery == []

    # Missing relatives.
    status, results_html, _, gallery, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Parent A", None), ("Parent B", [])],
        children_input=[("Child 1", [_png_bytes(10)])],
        pipeline_factory=empty_factory,
    )
    assert "Error" in status
    assert "at least 1 relative" in results_html
    assert gallery == []

    # Corrupt image bytes.
    status, results_html, warnings_html, gallery, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Parent A", [b"corrupt"])],
        children_input=[("Child 1", [_png_bytes(10)])],
        pipeline_factory=empty_factory,
    )
    assert "Error" in status
    assert "Parent A photo #1" in results_html
    assert "unreadable" in warnings_html.lower()
    assert gallery == []

    # All images have 0 detectable faces.
    status, results_html, warnings_html, gallery, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Parent A", [_png_bytes(10)])],
        children_input=[("Child 1", [_png_bytes(20)])],
        pipeline_factory=empty_factory,
    )
    assert "Error" in status
    assert "No detectable faces" in results_html
    assert "No detectable faces" in warnings_html
    assert gallery == []

    # Unknown model id.
    status, results_html, _, _, _ = run_comparison(
        model_id="invalid_model",
        relatives_input=[("Parent A", [_png_bytes(10)])],
        children_input=[("Child 1", [_png_bytes(20)])],
        pipeline_factory=empty_factory,
    )
    assert "Error" in status
    assert "Unknown model" in results_html


def test_html_escaping_prevents_injection_in_user_labels() -> None:
    factory = _make_factory({10: _basis_vec(0), 20: _basis_vec(1), 30: _basis_vec(0)})
    _, results_html, _, _, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[
            ("<script>alert(1)</script>", [_png_bytes(10)]),
            ("Parent B", [_png_bytes(20)]),
        ],
        children_input=[("<b>Child</b>", [_png_bytes(30)])],
        pipeline_factory=factory,
    )
    assert "<script>" not in results_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in results_html
    assert "&lt;b&gt;Child&lt;/b&gt;" in results_html


def test_ephemeral_privacy_writes_zero_files_to_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    factory = _make_factory({10: _basis_vec(0), 20: _basis_vec(1), 30: _basis_vec(0)})
    run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Mom", [_png_bytes(10)]), ("Dad", [_png_bytes(20)])],
        children_input=[("Child", [_png_bytes(30)])],
        pipeline_factory=factory,
    )
    assert list(tmp_path.rglob("*")) == []
