"""Milestone 1 contract, alignment, scoring, warning, and privacy smoke tests."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from face_roots.config import DEFAULT_MODEL_ID, EMBEDDING_DIM, MODEL_SPECS
from face_roots.models.align import align_face_112
from face_roots.pipeline import FamilySimilarityPipeline
from face_roots.scoring.calibration import (
    fit_unrelated_baseline,
    load_calibration_profile,
    save_calibration_profile,
)
from face_roots.scoring.metrics import (
    aggregate_embeddings,
    calibrated_likeness_pct,
    l2_normalize,
    relative_shares_pct,
)
from face_roots.types import (
    CalibrationProfile,
    FaceDetector,
    FaceEmbedder,
    PersonInput,
    QualityWarning,
)
from tests.conftest import FakeDetector, FakeEmbedder, make_face, make_landmarks, make_tagged_rgb


def _basis_vec(index: int) -> np.ndarray:
    vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vec[index] = 1.0
    return vec


def test_model_specs_wire_both_backbones() -> None:
    assert DEFAULT_MODEL_ID == "auraface_v1"
    assert set(MODEL_SPECS.keys()) == {"auraface_v1", "buffalo_l"}

    aura = MODEL_SPECS["auraface_v1"]
    assert aura.license == "Apache-2.0"
    assert aura.commercial_ok is True
    assert aura.source_type == "huggingface"
    assert aura.detector_filename == "scrfd_10g_bnkps.onnx"
    assert aura.embedder_filename == "glintr100.onnx"

    buffalo = MODEL_SPECS["buffalo_l"]
    assert buffalo.commercial_ok is False
    assert buffalo.source_type == "github_zip"
    assert buffalo.detector_filename == "det_10g.onnx"
    assert buffalo.embedder_filename == "w600k_r50.onnx"


def test_fakes_satisfy_core_protocols() -> None:
    assert isinstance(FakeDetector(), FaceDetector)
    assert isinstance(FakeEmbedder(), FaceEmbedder)


def test_align_face_112_output_shape_and_dtype() -> None:
    img = make_tagged_rgb(42, width=256, height=256)
    crop = align_face_112(img, make_landmarks(cx=128.0, cy=128.0, scale=1.0))
    assert crop.shape == (112, 112, 3)
    assert crop.dtype == np.uint8


def test_pipeline_compare_and_compare_many_with_multi_photo_averaging() -> None:
    mom_v1 = _basis_vec(0)
    dad_v1 = _basis_vec(1)
    # Child leans strongly toward Mom (cos ~ 0.894 vs ~0.447).
    child_v = l2_normalize(0.8 * mom_v1 + 0.4 * dad_v1)
    # Grandparent slightly orthogonal mix.
    grandpa_v = l2_normalize(0.2 * mom_v1 + 0.9 * _basis_vec(2))

    embedder = FakeEmbedder(
        vectors_by_tag={
            10: mom_v1,
            11: l2_normalize(0.95 * mom_v1 + 0.05 * dad_v1),
            20: dad_v1,
            30: grandpa_v,
            40: child_v,
        }
    )
    profile = CalibrationProfile(
        model_id=DEFAULT_MODEL_ID,
        mu_unrel=0.0,
        sigma_unrel=0.1,
        logistic_midpoint_z=3.0,
        logistic_slope=0.85,
        softmax_temperature=1.0,
        balanced_delta_z=0.5,
        low_match_min_z=1.5,
    )
    pipeline = FamilySimilarityPipeline(
        detector=FakeDetector(),
        embedder=embedder,
        calibration=profile,
    )

    subject = PersonInput("subject_1", "Subject A", [make_tagged_rgb(40)])
    relatives = [
        PersonInput("mom", "Mom", [make_tagged_rgb(10), make_tagged_rgb(11)]),
        PersonInput("dad", "Dad", [make_tagged_rgb(20)]),
        PersonInput("grandpa", "Grandpa", [make_tagged_rgb(30)]),
    ]
    result = pipeline.compare(subject, relatives)

    assert result.subject_id == "subject_1"
    assert result.subject_label == "Subject A"
    assert result.subject_embedding.num_photos_used == 1
    assert result.winner_label == "Mom"
    assert result.is_balanced is False
    assert result.is_low_overall_match is False
    assert result.relative_embeddings[0].num_photos_used == 2
    assert sum(s.relative_share_pct for s in result.scores) == pytest.approx(100.0, abs=1e-6)
    assert all(0.0 < s.calibrated_likeness_pct < 100.0 for s in result.scores)

    many = pipeline.compare_many(
        [subject, PersonInput("subject_2", "Subject B", [make_tagged_rgb(40)])],
        relatives,
    )
    assert len(many) == 2
    assert [r.subject_id for r in many] == ["subject_1", "subject_2"]
    assert many[0].winner_label == many[1].winner_label == "Mom"


def test_pipeline_warnings_no_face_multiple_faces_and_small_face() -> None:
    def handler(img: np.ndarray) -> list:
        tag = int(img[0, 0, 0])
        if tag == 1:
            return []  # no face
        if tag == 2:
            # Small face (40px < 60px) and larger face (100px) -> picks largest.
            return [
                make_face(bbox=(10.0, 10.0, 50.0, 50.0), score=0.9),
                make_face(bbox=(80.0, 80.0, 180.0, 180.0), score=0.95),
            ]
        if tag == 3:
            # Single tiny face (40px < 60px).
            return [make_face(bbox=(100.0, 100.0, 140.0, 140.0), score=0.9)]
        return [make_face()]

    pipeline = FamilySimilarityPipeline(
        detector=FakeDetector(handler=handler),
        embedder=FakeEmbedder(),
        min_face_px=60.0,
    )

    emb = pipeline.embed_person(
        PersonInput(
            "p1",
            "Parent",
            [make_tagged_rgb(1), make_tagged_rgb(2), make_tagged_rgb(3)],
        )
    )
    assert emb.num_photos_input == 3
    assert emb.num_photos_used == 2
    joined = "\n".join(emb.warnings)
    assert str(QualityWarning.NO_FACE) in joined
    assert str(QualityWarning.MULTIPLE_FACES) in joined
    assert str(QualityWarning.SMALL_FACE) in joined

    with pytest.raises(ValueError, match="No detectable faces"):
        pipeline.embed_person(PersonInput("empty", "Ghost", [make_tagged_rgb(1)]))


def test_scoring_invariants_balanced_and_low_match() -> None:
    shared = _basis_vec(5)
    orth = _basis_vec(6)
    embedder = FakeEmbedder(vectors_by_tag={10: shared, 20: shared, 30: orth})
    profile = CalibrationProfile(
        model_id=DEFAULT_MODEL_ID,
        mu_unrel=0.0,
        sigma_unrel=0.1,
        balanced_delta_z=0.5,
        low_match_min_z=1.5,
    )
    pipeline = FamilySimilarityPipeline(FakeDetector(), embedder, calibration=profile)

    # Identical parent embeddings -> balanced.
    balanced = pipeline.compare(
        PersonInput("c", "Kid", [make_tagged_rgb(10)]),
        [
            PersonInput("a", "Parent A", [make_tagged_rgb(10)]),
            PersonInput("b", "Parent B", [make_tagged_rgb(20)]),
        ],
    )
    assert balanced.is_balanced is True
    assert balanced.is_low_overall_match is False
    assert balanced.winner_label is None
    assert balanced.scores[0].relative_share_pct == pytest.approx(50.0, abs=1e-6)

    # Orthogonal embeddings (z == 0 < 1.5) -> low overall match.
    low = pipeline.compare(
        PersonInput("c", "Kid", [make_tagged_rgb(30)]),
        [
            PersonInput("a", "Parent A", [make_tagged_rgb(10)]),
            PersonInput("b", "Parent B", [make_tagged_rgb(20)]),
        ],
    )
    assert low.is_low_overall_match is True
    assert low.winner_label is None

    # Monotonicity and softmax sum-to-100 checks.
    assert calibrated_likeness_pct(0.0, profile) < calibrated_likeness_pct(3.0, profile)
    assert calibrated_likeness_pct(3.0, profile) < calibrated_likeness_pct(6.0, profile)
    assert sum(relative_shares_pct([1.0, 2.5, 4.0], temperature=0.8)) == pytest.approx(
        100.0, abs=1e-6
    )

    agg = aggregate_embeddings([_basis_vec(0), _basis_vec(1)])
    assert float(np.linalg.norm(agg)) == pytest.approx(1.0, abs=1e-6)


def test_calibration_profile_json_round_trip(tmp_path: Path) -> None:
    profile = fit_unrelated_baseline("auraface_v1", np.array([0.01, 0.03, -0.02, 0.06]))
    saved = save_calibration_profile(profile, calibration_dir=tmp_path)
    assert saved == tmp_path / "auraface_v1.json"

    loaded = load_calibration_profile("auraface_v1", calibration_dir=tmp_path)
    assert loaded == profile

    fallback = load_calibration_profile("missing_model", calibration_dir=tmp_path)
    assert fallback.model_id == "missing_model"
    assert fallback.num_pairs == 0


def test_pipeline_is_ephemeral_writes_no_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    pipeline = FamilySimilarityPipeline(FakeDetector(), FakeEmbedder())
    pipeline.compare(
        PersonInput("c", "Kid", [make_tagged_rgb(1)]),
        [
            PersonInput("m", "Mom", [make_tagged_rgb(2)]),
            PersonInput("d", "Dad", [make_tagged_rgb(3)]),
        ],
    )
    assert list(tmp_path.rglob("*")) == []


def test_pipeline_compare_many_is_ephemeral_writes_no_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    pipeline = FamilySimilarityPipeline(FakeDetector(), FakeEmbedder())
    results = pipeline.compare_many(
        [
            PersonInput("c1", "Kid 1", [make_tagged_rgb(1), make_tagged_rgb(2)]),
            PersonInput("c2", "Kid 2", [make_tagged_rgb(3)]),
        ],
        [
            PersonInput("m", "Mom", [make_tagged_rgb(4), make_tagged_rgb(5)]),
            PersonInput("d", "Dad", [make_tagged_rgb(6)]),
            PersonInput("g", "Grandma", [make_tagged_rgb(7)]),
        ],
    )
    assert len(results) == 2
    assert list(tmp_path.rglob("*")) == []


def test_pipeline_max_photos_per_person_warning_and_truncation() -> None:
    pipeline = FamilySimilarityPipeline(
        FakeDetector(),
        FakeEmbedder(),
        max_photos_per_person=5,
    )
    photos = [make_tagged_rgb(i + 1) for i in range(6)]
    emb = pipeline.embed_person(PersonInput("p", "Parent", photos))
    assert emb.num_photos_input == 6
    assert emb.num_photos_used == 5
    assert len(emb.aligned_crops) == 5
    assert any("using first 5 of 6 photos" in w for w in emb.warnings)


def test_pipeline_rejects_empty_inputs() -> None:
    pipeline = FamilySimilarityPipeline(FakeDetector(), FakeEmbedder())
    kid = PersonInput("c", "Kid", [make_tagged_rgb(1)])
    mom = PersonInput("m", "Mom", [make_tagged_rgb(2)])

    with pytest.raises(ValueError, match="At least one photo"):
        pipeline.embed_person(PersonInput("x", "Empty", []))
    with pytest.raises(ValueError, match="At least one relative"):
        pipeline.compare(kid, [])
    with pytest.raises(ValueError, match="At least one subject"):
        pipeline.compare_many([], [mom])
    with pytest.raises(ValueError, match="At least one relative"):
        pipeline.compare_many([kid], [])


def test_no_forbidden_imports_in_src() -> None:
    forbidden = {"insightface", "torch", "torchvision", "torchaudio"}
    src_root = Path(__file__).resolve().parent.parent / "src" / "face_roots"
    offenders: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        offenders.append(f"{py_file}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    offenders.append(f"{py_file}: from {node.module} import ...")
    assert offenders == [], f"Forbidden imports detected: {offenders}"


def test_pipeline_resilience_and_calibration_model_id_guard() -> None:
    # Mismatched calibration model_id must be rejected.
    wrong_profile = CalibrationProfile(model_id="buffalo_l")
    with pytest.raises(ValueError, match="model_id mismatch"):
        FamilySimilarityPipeline(
            FakeDetector(),
            FakeEmbedder(model_id="auraface_v1"),
            calibration=wrong_profile,
        )

    # Degenerate landmarks in one photo warn and keep other good photos.
    def handler(img: np.ndarray) -> list:
        tag = int(img[0, 0, 0])
        if tag == 99:
            return []
        if tag == 88:
            from face_roots.types import DetectedFace

            return [
                DetectedFace(
                    bbox=(10.0, 10.0, 100.0, 100.0),
                    score=0.9,
                    landmarks_5=np.full((5, 2), 50.0, dtype=np.float32),
                    face_size_px=90.0,
                )
            ]
        return [make_face()]

    pipeline = FamilySimilarityPipeline(FakeDetector(handler=handler), FakeEmbedder())
    emb = pipeline.embed_person(
        PersonInput("p1", "Parent", [make_tagged_rgb(88), make_tagged_rgb(10)])
    )
    assert emb.num_photos_used == 1
    assert any("alignment/embedding failed" in w for w in emb.warnings)

    # One faceless subject in the middle must not cancel or misalign other valid subjects.
    results = pipeline.compare_many(
        subjects=[
            PersonInput("s1", "Subject 1", [make_tagged_rgb(20)]),
            PersonInput("s_bad", "Faceless Subject", [make_tagged_rgb(99)]),
            PersonInput("s3", "Subject 3", [make_tagged_rgb(21)]),
        ],
        relatives=[
            PersonInput("r_ok", "Mom", [make_tagged_rgb(10)]),
            PersonInput("r_bad", "Ghost Relative", [make_tagged_rgb(99)]),
        ],
    )
    assert [r.subject_id for r in results] == ["s1", "s3"]
    assert [r.subject_label for r in results] == ["Subject 1", "Subject 3"]
    assert all(len(r.relative_embeddings) == 1 for r in results)
    # Relative skip warning propagates to EVERY subject result.
    assert all("Ghost Relative" in "\n".join(r.warnings) for r in results)
    # Subject skip warning is preserved on results[0].
    assert "Faceless Subject" in "\n".join(results[0].warnings)


def test_pipeline_loads_committed_calibration_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    pipeline = FamilySimilarityPipeline(FakeDetector(), FakeEmbedder(model_id="auraface_v1"))
    assert pipeline.calibration.model_id == "auraface_v1"
    assert pipeline.calibration.num_pairs > 0

    with pytest.warns(UserWarning, match="Calibration profile not found"):
        fallback_pipeline = FamilySimilarityPipeline(
            FakeDetector(),
            FakeEmbedder(model_id="uncalibrated_test_model"),
        )
    assert fallback_pipeline.calibration.num_pairs == 0
