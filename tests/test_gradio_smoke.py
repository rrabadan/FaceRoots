"""Offline smoke tests for the Gradio UI (no model weights or network required)."""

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
    DEFAULT_RELATIVE_NAMES,
    DEFAULT_SUBJECT_NAMES,
    MAX_RELATIVES,
    MAX_SUBJECTS,
    build_app,
    configure_gradio_temp_dir,
    decode_image_to_rgb,
    format_license_badge,
    resolve_allowed_model_ids,
    run_comparison,
)
from face_roots.config import DEFAULT_MODEL_ID, EMBEDDING_DIM
from face_roots.pipeline import FamilySimilarityPipeline
from face_roots.scoring.metrics import l2_normalize
from face_roots.types import CalibrationProfile, QualityWarning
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

    # Score explainer and Advanced / Debug accordions must be collapsed by default.
    accordions = [c for c in app.blocks.values() if isinstance(c, gr.Accordion)]
    explainer_accordions = [
        a for a in accordions if a.label == "How to read these scores (and the math)"
    ]
    assert len(explainer_accordions) == 1
    assert explainer_accordions[0].open is False

    debug_accordions = [a for a in accordions if a.label == "Advanced / Debug"]
    assert len(debug_accordions) == 1
    assert debug_accordions[0].open is False

    # Generalized defaults and age/gender similarity note must be rendered.
    assert DEFAULT_SUBJECT_NAMES[0] == "Person to Compare"
    assert DEFAULT_RELATIVE_NAMES[:2] == ("Relative 1", "Relative 2")
    textbox_values = {b.value for b in app.blocks.values() if isinstance(b, gr.Textbox)}
    assert "Person to Compare" in textbox_values
    assert "Relative 1" in textbox_values
    assert "Relative 2" in textbox_values
    button_values = {b.value for b in app.blocks.values() if isinstance(b, gr.Button)}
    assert "+ Add Relative" in button_values
    markdown_values = [
        str(b.value) for b in app.blocks.values() if isinstance(b, gr.Markdown) and b.value
    ]
    assert any(
        "Scores reflect visual similarity and can be influenced by age and gender similarity."
        in text
        for text in markdown_values
    )
    explainer_md = next(
        b
        for b in app.blocks.values()
        if isinstance(b, gr.Markdown) and b.value and "mean pairwise cosine" in str(b.value).lower()
    )
    delims = {(d["left"], d["right"]) for d in explainer_md.latex_delimiters}
    assert ("$$", "$$") in delims
    assert ("$", "$") in delims

    explainer_text = "\n".join(markdown_values).lower()
    assert "dna/genetic" in explainer_text
    assert "mean pairwise cosine" in explainer_text
    assert "z-score" in explainer_text
    assert "softmax" in explainer_text
    html_values = [str(b.value) for b in app.blocks.values() if isinstance(b, gr.HTML) and b.value]
    assert "poc" not in "\n".join([*markdown_values, *html_values]).lower()


def test_build_app_compare_handler_wiring() -> None:
    mom = _basis_vec(0)
    dad = _basis_vec(1)
    subject = l2_normalize(0.9 * mom + 0.1 * dad)
    factory = _make_factory({10: mom, 20: dad, 30: subject})
    app = build_app(pipeline_factory=factory)

    compare_dep = next(
        dep for dep in app.fns.values() if dep.fn.__name__ == "_handle_compare"
    )
    subject_names = ["Person to Compare", "Person 2", "Person 3", "Person 4"]
    subject_files = [[_png_bytes(30)], None, None, None]
    rel_names = ["Mom", "Dad", "Relative 3", "Relative 4", "Relative 5", "Relative 6"]
    rel_files = [[_png_bytes(10)], [_png_bytes(20)], None, None, None, None]

    status, results_html, warnings_html, crops_html, debug_md, *cleared_files = compare_dep.fn(
        "auraface_v1",
        1,
        2,
        *subject_names,
        *subject_files,
        *rel_names,
        *rel_files,
    )
    assert "AuraFace" in status
    assert "Closest match: Mom" in results_html
    assert warnings_html == ""
    assert crops_html.count("data:image/png;base64,") == 3
    assert "mu_unrel" in debug_md
    assert len(cleared_files) == MAX_SUBJECTS + MAX_RELATIVES
    assert all(update.get("value") is None for update in cleared_files)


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
        subjects_input=[("Person to Compare", [_png_bytes(30)])],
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
        subjects_input=[
            ("Alice", [_png_bytes(40)]),
            ("Bob", [_png_bytes(41)]),
        ],
        pipeline_factory=factory,
    )

    assert "2" in status and "3" in status
    assert "Closest match: Mom" in results_html
    assert "Closest match: Grandma" in results_html
    assert warnings_html == ""
    # 2 subjects (1 each) + Mom (5) + Dad (1) + Grandma (1) = 9 unique crops.
    assert len(gallery) == 9
    assert all(crop.shape == (112, 112, 3) for crop, _ in gallery)
    # Multi-photo averaging reflected in debug photo counts.
    assert "| Mom | Relative | 5 | 5 |" in debug_md
    assert "| Alice | Subject | 1 | 1 |" in debug_md
    assert "| Bob | Subject | 1 | 1 |" in debug_md


def test_six_photos_triggers_truncation_warning() -> None:
    vec = _basis_vec(0)
    factory = _make_factory({10: vec, 20: _basis_vec(1), 30: vec})
    _, _, warnings_html, gallery, debug_md = run_comparison(
        model_id="auraface_v1",
        relatives_input=[
            ("Mom", [_png_bytes(10) for _ in range(6)]),
            ("Dad", [_png_bytes(20)]),
        ],
        subjects_input=[("Child", [_png_bytes(30)])],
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
        subjects_input=[("Child", [_png_bytes(10)])],
        pipeline_factory=factory,
    )
    assert BADGE_BALANCED in balanced_html
    assert BADGE_LOW_MATCH not in balanced_html
    assert "Closest match:" not in balanced_html

    _, low_html, _, _, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Parent A", [_png_bytes(10)]), ("Parent B", [_png_bytes(20)])],
        subjects_input=[("Child", [_png_bytes(30)])],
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
        subjects_input=[("Child", [_png_bytes(5)])],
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
            subjects_input=[("Child", [_png_bytes(30)])],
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

    # Missing subjects.
    status, results_html, _, gallery, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Relative 1", [_png_bytes(10)])],
        subjects_input=[("Person to Compare", [])],
        pipeline_factory=empty_factory,
    )
    assert "Error" in status
    assert "at least 1 person to compare" in results_html
    assert gallery == []

    # Missing relatives.
    status, results_html, _, gallery, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Parent A", None), ("Parent B", [])],
        subjects_input=[("Child 1", [_png_bytes(10)])],
        pipeline_factory=empty_factory,
    )
    assert "Error" in status
    assert "at least 1 relative" in results_html
    assert gallery == []

    # Corrupt image bytes.
    status, results_html, warnings_html, gallery, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Parent A", [b"corrupt"])],
        subjects_input=[("Child 1", [_png_bytes(10)])],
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
        subjects_input=[("Child 1", [_png_bytes(20)])],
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
        subjects_input=[("Child 1", [_png_bytes(20)])],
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
        subjects_input=[("<b>Child</b>", [_png_bytes(30)])],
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
        subjects_input=[("Child", [_png_bytes(30)])],
        pipeline_factory=factory,
    )
    assert list(tmp_path.rglob("*")) == []


def test_configure_gradio_temp_dir_uses_dev_shm_and_respects_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    assert configure_gradio_temp_dir() == tmp_path

    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)
    shm = Path("/dev/shm")
    if shm.is_dir():
        chosen = configure_gradio_temp_dir()
        assert chosen is not None
        assert chosen.is_relative_to(shm)


def test_gradio_http_upload_cleanup_inline_crops_and_no_second_client_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from starlette.testclient import TestClient

    temp_dir = tmp_path / "gradio_tmp"
    temp_dir.mkdir()
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(temp_dir))

    mom = _basis_vec(0)
    dad = _basis_vec(1)
    kid = l2_normalize(0.9 * mom + 0.1 * dad)
    demo = build_app(pipeline_factory=_make_factory({10: mom, 20: dad, 30: kid}))
    assert demo.delete_cache == (60, 60)

    asgi_app = gr.routes.App.create_app(demo)
    client_a = TestClient(asgi_app)
    client_b = TestClient(asgi_app)

    uploaded_paths: list[str] = []
    for name, tag in (("mom.png", 10), ("dad.png", 20), ("kid.png", 30)):
        resp = client_a.post(
            "/gradio_api/upload",
            files={"files": (name, _png_bytes(tag), "image/png")},
        )
        assert resp.status_code == 200, resp.text
        uploaded_paths.extend(resp.json())

    assert len(uploaded_paths) == 3
    for p in uploaded_paths:
        assert Path(p).is_file()
        assert Path(p).resolve().is_relative_to(temp_dir.resolve())

    compare_dep = next(dep for dep in demo.fns.values() if dep.fn.__name__ == "_handle_compare")
    subject_names = ["Person to Compare", "Person 2", "Person 3", "Person 4"]
    subject_files = [[uploaded_paths[2]], None, None, None]
    rel_names = ["Mom", "Dad", "Relative 3", "Relative 4", "Relative 5", "Relative 6"]
    rel_files = [[uploaded_paths[0]], [uploaded_paths[1]], None, None, None, None]

    status, results_html, warnings_html, crops_html, debug_md, *_ = compare_dep.fn(
        "auraface_v1",
        1,
        2,
        *subject_names,
        *subject_files,
        *rel_names,
        *rel_files,
    )
    assert "Closest match: Mom" in results_html
    assert warnings_html == ""
    assert crops_html.count("data:image/png;base64,") == 3
    assert "mu_unrel" in debug_md
    assert "runs locally" not in status.lower()

    # All uploaded files must be deleted immediately and zero image files left behind.
    for p in uploaded_paths:
        assert not Path(p).exists()
        dl = client_b.get(f"/gradio_api/file={p}")
        assert dl.status_code in (403, 404)

    remaining_images = [
        p for p in temp_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg"}
    ]
    assert remaining_images == []


def test_decode_limits_and_photo_cap_before_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.gradio_app as gradio_mod

    # Oversized bytes rejected before decoding.
    with pytest.raises(ValueError, match="file size"):
        decode_image_to_rgb(b"x" * 1024, max_bytes=128)

    # Oversized file on disk rejected before reading.
    big_file = tmp_path / "big.png"
    big_file.write_bytes(b"x" * 1024)
    with pytest.raises(ValueError, match="file size"):
        decode_image_to_rgb(big_file, max_bytes=128)

    # Oversized pixel dimensions rejected before full decode.
    wide_png = _png_bytes(10, width=200, height=200)
    with pytest.raises(ValueError, match="pixel limit"):
        decode_image_to_rgb(wide_png, max_pixels=10_000)

    # 12 uploads with corrupt 6th photo: only first 5 decoded, corrupt 6th ignored.
    decode_calls = 0
    real_decode = gradio_mod.decode_image_to_rgb

    def counting_decode(item, **kwargs):
        nonlocal decode_calls
        decode_calls += 1
        return real_decode(item, **kwargs)

    monkeypatch.setattr(gradio_mod, "decode_image_to_rgb", counting_decode)
    mom_uploads = [_png_bytes(10) for _ in range(5)] + [b"corrupt-6th"] + [
        _png_bytes(10) for _ in range(6)
    ]
    factory = _make_factory({10: _basis_vec(0), 20: _basis_vec(1), 30: _basis_vec(0)})
    status, results_html, warnings_html, gallery, debug_md = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Mom", mom_uploads), ("Dad", [_png_bytes(20)])],
        subjects_input=[("Child", [_png_bytes(30)])],
        pipeline_factory=factory,
    )
    assert "Unable to complete" not in results_html
    assert "first 5 of 12" in warnings_html
    assert "| Mom | Relative | 5 | 12 |" in debug_md
    assert decode_calls == 7  # 5 Mom + 1 Dad + 1 Child (photos 6..12 never decoded)
    assert len(gallery) == 7

    # One corrupt photo alongside a good photo warns and succeeds.
    _, results_html2, warnings_html2, gallery2, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Mom", [b"corrupt", _png_bytes(10)]), ("Dad", [_png_bytes(20)])],
        subjects_input=[("Child", [_png_bytes(30)])],
        pipeline_factory=factory,
    )
    assert "Unable to complete" not in results_html2
    assert "unreadable" in warnings_html2.lower()
    assert len(gallery2) == 3


def test_privacy_banner_wording_is_accurate() -> None:
    demo = build_app(pipeline_factory=_make_factory({}))
    html_values = [b.value for b in demo.blocks.values() if isinstance(b, gr.HTML) and b.value]
    banner = next(v for v in html_values if "Privacy" in v)
    assert "runs locally" not in banner.lower()
    assert "never saved to disk" not in banner.lower()
    assert "/dev/shm" in banner
    assert "inline" in banner.lower()
    assert "unsubmitted uploads" in banner.lower()


def test_gradio_http_upload_routes_into_dev_shm_when_env_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shm = Path("/dev/shm")
    if not shm.is_dir():
        pytest.skip("/dev/shm unavailable")

    from starlette.testclient import TestClient

    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)
    mom = _basis_vec(0)
    dad = _basis_vec(1)
    kid = l2_normalize(0.9 * mom + 0.1 * dad)
    demo = build_app(pipeline_factory=_make_factory({10: mom, 20: dad, 30: kid}))
    cache_path = Path(demo.GRADIO_CACHE).resolve()
    assert cache_path.is_relative_to(shm.resolve())

    asgi_app = gr.routes.App.create_app(demo)
    client = TestClient(asgi_app)
    uploaded_paths: list[str] = []
    for name, tag in (("mom.png", 10), ("dad.png", 20), ("kid.png", 30)):
        resp = client.post(
            "/gradio_api/upload",
            files={"files": (name, _png_bytes(tag), "image/png")},
        )
        assert resp.status_code == 200, resp.text
        uploaded_paths.extend(resp.json())

    for p in uploaded_paths:
        assert Path(p).resolve().is_relative_to(cache_path)

    compare_dep = next(dep for dep in demo.fns.values() if dep.fn.__name__ == "_handle_compare")
    subject_files = [[uploaded_paths[2]], None, None, None]
    rel_files = [[uploaded_paths[0]], [uploaded_paths[1]], None, None, None, None]
    compare_dep.fn(
        "auraface_v1",
        1,
        2,
        "Person to Compare",
        "Person 2",
        "Person 3",
        "Person 4",
        *subject_files,
        "Mom",
        "Dad",
        "Relative 3",
        "Relative 4",
        "Relative 5",
        "Relative 6",
        *rel_files,
    )
    for p in uploaded_paths:
        assert not Path(p).exists()


def test_per_run_pixel_budget_and_relative_corrupt_and_empty_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.gradio_app as gradio_mod

    # 1. Per-run pixel budget rejects images once remaining budget is exhausted.
    monkeypatch.setattr(gradio_mod, "MAX_TOTAL_PIXELS_PER_RUN", 20_000)
    factory = _make_factory({10: _basis_vec(0), 20: _basis_vec(1), 30: _basis_vec(0)})
    img_10k = _png_bytes(10, width=100, height=100)  # 10,000 px each
    _, results_html, warnings_html, _, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Mom", [img_10k, img_10k, img_10k]), ("Dad", [img_10k])],
        subjects_input=[("Child", [img_10k])],
        pipeline_factory=factory,
    )
    assert "pixel" in warnings_html.lower()
    assert "Unable to complete" in results_html

    # 2. Relative A fully corrupt, Relative B valid -> compares against B with warning.
    monkeypatch.setattr(gradio_mod, "MAX_TOTAL_PIXELS_PER_RUN", 100_000_000)
    _, results_html2, warnings_html2, gallery2, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Parent A", [b"corrupt"]), ("Parent B", [_png_bytes(20)])],
        subjects_input=[("Child", [_png_bytes(30)])],
        pipeline_factory=factory,
    )
    assert "Unable to complete" not in results_html2
    assert "Parent B" in results_html2
    assert "Parent A photo #1" in warnings_html2
    assert len(gallery2) == 2

    # 3. Empty results list returned by pipeline yields clean error instead of IndexError.
    class _EmptyPipeline:
        calibration = _make_profile()

        def compare_many(self, subjects, relatives):
            return []

    status, err_html, _, gallery3, _ = run_comparison(
        model_id="auraface_v1",
        relatives_input=[("Parent A", [_png_bytes(10)])],
        subjects_input=[("Child 1", [_png_bytes(30)]), ("Child 2", [_png_bytes(30)])],
        pipeline_factory=lambda _mid: _EmptyPipeline(),  # type: ignore[arg-type,return-value]
    )
    assert "Error" in status
    assert "No comparison results" in err_html
    assert gallery3 == []


def test_cleanup_cache_dir_fallback_and_unlink_warning_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    from types import SimpleNamespace

    import app.gradio_app as gradio_mod

    # Fallback to GRADIO_TEMP_DIR when GRADIO_CACHE is missing.
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    assert gradio_mod._resolve_gradio_cache_dir(SimpleNamespace()) == tmp_path

    # Warning logged when cache dir cannot be resolved and files were uploaded.
    with caplog.at_level(logging.WARNING, logger=gradio_mod.__name__):
        gradio_mod._cleanup_gradio_uploads([str(tmp_path / "orphan.png")], cache_dir=None)
    assert any("cache directory unknown" in r.message for r in caplog.records)

    # Warning logged (with filename) when unlink raises OSError.
    target = tmp_path / "locked.png"
    target.write_bytes(b"png")
    orig_unlink = Path.unlink

    def failing_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == target.resolve():
            raise OSError("permission denied")
        orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", failing_unlink)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=gradio_mod.__name__):
        gradio_mod._cleanup_gradio_uploads([str(target)], cache_dir=tmp_path)
    assert any(
        "locked.png" in r.message and "permission denied" in r.message for r in caplog.records
    )


def test_allowed_model_ids_restricts_ui_and_rejects_disallowed_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.delenv("FACEROOTS_ALLOWED_MODELS", raising=False)

    # Local default exposes both models and hides Public Space Notice.
    local_app = build_app(pipeline_factory=_make_factory({}))
    local_dd = next(b for b in local_app.blocks.values() if isinstance(b, gr.Dropdown))
    assert [value for _, value in local_dd.choices] == ["auraface_v1", "buffalo_l"]
    assert local_dd.interactive is True
    local_html = [b.value for b in local_app.blocks.values() if isinstance(b, gr.HTML) and b.value]
    assert not any("Public Space Notice" in v for v in local_html)

    # Explicit AuraFace-only restriction hides buffalo_l and blocks backend calls.
    calls: list[str] = []
    restricted_app = build_app(
        pipeline_factory=_make_factory({}, calls=calls),
        allowed_model_ids=("auraface_v1",),
    )
    dd = next(b for b in restricted_app.blocks.values() if isinstance(b, gr.Dropdown))
    assert [value for _, value in dd.choices] == ["auraface_v1"]
    assert dd.value == "auraface_v1"
    assert dd.interactive is False

    status, err_html, _, gallery, _ = run_comparison(
        model_id="buffalo_l",
        relatives_input=[("Relative 1", [_png_bytes(10)])],
        subjects_input=[("Person to Compare", [_png_bytes(20)])],
        pipeline_factory=_make_factory({}, calls=calls),
        allowed_model_ids=("auraface_v1",),
    )
    assert "Error" in status
    assert "not enabled" in err_html
    assert gallery == []
    assert calls == []

    # Handler also enforces allowed_model_ids against crafted model IDs.
    compare_dep = next(
        dep for dep in restricted_app.fns.values() if dep.fn.__name__ == "_handle_compare"
    )
    status_h, err_h, *_ = compare_dep.fn(
        "buffalo_l",
        1,
        2,
        "Person to Compare",
        "Person 2",
        "Person 3",
        "Person 4",
        [_png_bytes(20)],
        None,
        None,
        None,
        "Relative 1",
        "Relative 2",
        "Relative 3",
        "Relative 4",
        "Relative 5",
        "Relative 6",
        [_png_bytes(10)],
        None,
        None,
        None,
        None,
        None,
    )
    assert "Error" in status_h
    assert "not enabled" in err_h
    assert calls == []


def test_space_id_and_env_allowed_models_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPACE_ID", "owner/FaceRoots")
    monkeypatch.delenv("FACEROOTS_ALLOWED_MODELS", raising=False)

    assert resolve_allowed_model_ids() == ("auraface_v1",)
    space_app = build_app(pipeline_factory=_make_factory({}))
    dd = next(b for b in space_app.blocks.values() if isinstance(b, gr.Dropdown))
    assert [value for _, value in dd.choices] == ["auraface_v1"]
    assert dd.interactive is False

    html_values = [b.value for b in space_app.blocks.values() if isinstance(b, gr.HTML) and b.value]
    assert not any("Public Space Notice" in v for v in html_values)
    banner = next(v for v in html_values if "Privacy" in v)
    assert "run faceroots locally" in banner.lower()
    assert "personal photos" in banner.lower()

    # FACEROOTS_ALLOWED_MODELS overrides SPACE_ID default.
    monkeypatch.setenv("FACEROOTS_ALLOWED_MODELS", "auraface_v1, buffalo_l, auraface_v1")
    assert resolve_allowed_model_ids() == ("auraface_v1", "buffalo_l")

    monkeypatch.setenv("FACEROOTS_ALLOWED_MODELS", " , ")
    with pytest.raises(ValueError, match="At least one valid model_id"):
        resolve_allowed_model_ids()

    monkeypatch.setenv("FACEROOTS_ALLOWED_MODELS", "unknown_model")
    with pytest.raises(KeyError, match="Unknown model_id"):
        resolve_allowed_model_ids()


def test_hf_space_entrypoint_requirements_and_frontmatter() -> None:
    import app.hf_space as hf_space

    assert hf_space.SPACE_ALLOWED_MODELS == ("auraface_v1",)

    repo_root = Path(__file__).resolve().parent.parent
    reqs_path = repo_root / "requirements.txt"
    assert reqs_path.is_file()
    reqs_text = reqs_path.read_text(encoding="utf-8").lower()
    pkg_names: list[str] = []
    for line in reqs_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        pkg = stripped.split(">=")[0].split("==")[0].split("<")[0].strip()
        assert pkg not in {"torch", "torchvision", "torchaudio", "insightface"}
        pkg_names.append(pkg)
    assert "onnxruntime-gpu" in pkg_names
    assert "onnxruntime" not in pkg_names

    readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
    assert readme_text.startswith("---\n")
    frontmatter = readme_text.split("---\n", 2)[1]
    assert "sdk: gradio" in frontmatter
    assert "sdk_version: 6.34.0" in frontmatter
    assert "app_file: app/hf_space.py" in frontmatter
    assert (repo_root / "app" / "hf_space.py").is_file()

    allowed_colors = {"red", "yellow", "green", "blue", "indigo", "purple", "pink", "gray"}
    fm_map = dict(
        line.split(":", 1) for line in frontmatter.splitlines() if ":" in line
    )
    assert fm_map["colorFrom"].strip() in allowed_colors
    assert fm_map["colorTo"].strip() in allowed_colors
    assert fm_map["python_version"].strip() == '"3.12"'
    assert len(fm_map["short_description"].strip()) <= 60


def test_zerogpu_decorator_and_top_level_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    import app.gradio_app as gradio_mod

    # Local mode (SPACES_ZERO_GPU unset) returns identity decorator.
    monkeypatch.delenv("SPACES_ZERO_GPU", raising=False)

    def sample(x: int) -> int:
        return x + 1

    assert gradio_mod._maybe_zero_gpu_decorator(duration=60)(sample) is sample

    # ZeroGPU mode applies spaces.GPU(duration=60).
    recorded_durations: list[int] = []
    wrapped_sentinel = object()

    fake_spaces = types.ModuleType("spaces")

    def fake_gpu(*, duration: int = 60):
        recorded_durations.append(duration)

        def _dec(fn):
            return wrapped_sentinel

        return _dec

    fake_spaces.GPU = fake_gpu  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spaces", fake_spaces)
    monkeypatch.setenv("SPACES_ZERO_GPU", "1")
    assert gradio_mod._maybe_zero_gpu_decorator(duration=60)(sample) is wrapped_sentinel
    assert recorded_durations == [60]

    # Top-level runner delegates through _get_default_pipeline_factory() locally,
    # and creates a fresh factory per call under SPACES_ZERO_GPU=1.
    mom = _basis_vec(0)
    dad = _basis_vec(1)
    subject = l2_normalize(0.9 * mom + 0.1 * dad)
    local_factory = _make_factory({10: mom, 20: dad, 30: subject})
    zero_factory = _make_factory({10: mom, 20: dad, 30: subject})
    local_calls = 0
    fresh_calls = 0

    def get_local_factory():
        nonlocal local_calls
        local_calls += 1
        return local_factory

    def get_fresh_factory():
        nonlocal fresh_calls
        fresh_calls += 1
        return zero_factory

    monkeypatch.setattr(gradio_mod, "_get_default_pipeline_factory", get_local_factory)
    monkeypatch.setattr(gradio_mod, "create_default_pipeline_factory", get_fresh_factory)

    monkeypatch.delenv("SPACES_ZERO_GPU", raising=False)
    status, results_html, warnings_html, gallery, _ = (
        gradio_mod._run_default_comparison_on_device(
            model_id="auraface_v1",
            relatives_input=[("Mom", [_png_bytes(10)]), ("Dad", [_png_bytes(20)])],
            subjects_input=[("Person to Compare", [_png_bytes(30)])],
            allowed_model_ids=("auraface_v1",),
        )
    )
    assert "AuraFace" in status
    assert "Closest match: Mom" in results_html
    assert warnings_html == ""
    assert len(gallery) == 3
    assert local_calls == 1 and fresh_calls == 0

    monkeypatch.setenv("SPACES_ZERO_GPU", "1")
    gradio_mod._run_default_comparison_on_device(
        model_id="auraface_v1",
        relatives_input=[("Mom", [_png_bytes(10)]), ("Dad", [_png_bytes(20)])],
        subjects_input=[("Person to Compare", [_png_bytes(30)])],
        allowed_model_ids=("auraface_v1",),
    )
    assert local_calls == 1 and fresh_calls == 1
