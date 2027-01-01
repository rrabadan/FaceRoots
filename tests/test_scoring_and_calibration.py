"""Comprehensive offline unit tests for scoring math, calibration, and eval scripts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.io import savemat

from face_roots.config import DEFAULT_CALIBRATION_DIR, EMBEDDING_DIM
from face_roots.pipeline import FamilySimilarityPipeline
from face_roots.scoring.calibration import (
    MIN_SIGMA_UNREL,
    calibration_path_for,
    default_calibration_profile,
    fit_unrelated_baseline,
    load_calibration_profile,
    save_calibration_profile,
)
from face_roots.scoring.metrics import (
    aggregate_embeddings,
    calibrated_likeness_pct,
    cosine_similarity,
    l2_normalize,
    mean_pairwise_cosine,
    relative_shares_pct,
    score_relatives,
    z_score,
)
from face_roots.types import CalibrationProfile, DetectedFace, PersonEmbedding
from scripts import calibrate_lfw, eval_families
from tests.conftest import FakeDetector, make_face, make_tagged_rgb


def _basis(idx: int, dim: int = EMBEDDING_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[idx] = 1.0
    return vec


def _make_person_embedding(
    person_id: str,
    label: str,
    vec: np.ndarray,
    warnings: tuple[str, ...] = (),
) -> PersonEmbedding:
    normed = l2_normalize(vec)
    return PersonEmbedding(
        person_id=person_id,
        label=label,
        embedding=normed,
        num_photos_used=1,
        num_photos_input=1,
        warnings=warnings,
        aligned_crops=(np.zeros((112, 112, 3), dtype=np.uint8),),
    )


def _save_tagged_image(path: Path, tag: int, size: tuple[int, int] = (128, 128)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = make_tagged_rgb(tag, width=size[0], height=size[1])
    Image.fromarray(arr, mode="RGB").save(path)


class _CountingDetector:
    """Fake detector counting calls per image pixel tag."""

    def __init__(self, zero_face_tags: set[int] | None = None) -> None:
        self.zero_face_tags = zero_face_tags or set()
        self.calls: dict[int, int] = {}

    def detect(self, image_rgb: np.ndarray) -> list[DetectedFace]:
        tag = int(image_rgb[0, 0, 0])
        self.calls[tag] = self.calls.get(tag, 0) + 1
        if tag in self.zero_face_tags:
            return []
        return [make_face(bbox=(16.0, 16.0, 112.0, 112.0), score=0.99)]


class _CountingEmbedder:
    """Fake embedder counting calls and returning configured vectors by pixel tag."""

    def __init__(self, vectors_by_tag: dict[int, np.ndarray], model_id: str = "auraface_v1"):
        self._model_id = model_id
        self._vectors_by_tag = vectors_by_tag
        self.calls: dict[int, int] = {}

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed(self, aligned_rgb_112: np.ndarray) -> np.ndarray:
        tag = int(aligned_rgb_112[56, 56, 0])
        self.calls[tag] = self.calls.get(tag, 0) + 1
        return l2_normalize(self._vectors_by_tag[tag])


# ---------------------------------------------------------------------------
# Scoring math invariants
# ---------------------------------------------------------------------------


def test_l2_normalize_valid_and_edge_cases() -> None:
    vec = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert vec.dtype == np.float32
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(vec, [0.6, 0.8], atol=1e-6)

    # Large finite float32 values should not overflow during norm computation.
    huge = np.array([1e25, 1e25], dtype=np.float32)
    huge_normed = l2_normalize(huge)
    assert np.all(np.isfinite(huge_normed))
    assert float(np.linalg.norm(huge_normed)) == pytest.approx(1.0, abs=1e-6)

    with pytest.raises(ValueError, match="empty"):
        l2_normalize(np.array([], dtype=np.float32))
    with pytest.raises(ValueError, match="invalid norm"):
        l2_normalize(np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        l2_normalize(np.array([1.0, np.nan], dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        l2_normalize(np.array([1.0, np.inf], dtype=np.float32))


def test_aggregate_embeddings_invariants() -> None:
    v1 = _basis(0) * 10.0  # unnormalized input still weighted equally
    v2 = _basis(1) * 0.1
    agg = aggregate_embeddings([v1, v2])
    assert agg.dtype == np.float32
    assert float(np.linalg.norm(agg)) == pytest.approx(1.0, abs=1e-6)
    assert agg[0] == pytest.approx(agg[1], abs=1e-6)

    with pytest.raises(ValueError, match="empty"):
        aggregate_embeddings([])
    with pytest.raises(ValueError, match="invalid norm"):
        aggregate_embeddings([_basis(0), -_basis(0)])


def test_cosine_similarity_bounds_and_validation() -> None:
    a = _basis(0) * 5.0
    b = _basis(1) * 2.0
    assert cosine_similarity(a, a) == pytest.approx(1.0, abs=1e-6)
    assert cosine_similarity(a, -a) == pytest.approx(-1.0, abs=1e-6)
    assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError, match="shapes"):
        cosine_similarity(np.ones(3), np.ones(4))


def test_z_score_sigma_floor_and_non_finite() -> None:
    tiny_sigma = CalibrationProfile(model_id="auraface_v1", mu_unrel=0.0, sigma_unrel=1e-12)
    z = z_score(0.001, tiny_sigma)
    assert z == pytest.approx(0.001 / MIN_SIGMA_UNREL, rel=1e-6)
    assert math.isfinite(z)

    with pytest.raises(ValueError, match="Non-finite"):
        z_score(float("nan"), tiny_sigma)
    with pytest.raises(ValueError, match="Non-finite"):
        z_score(float("inf"), tiny_sigma)


def test_calibrated_likeness_pct_monotonic_and_bounded() -> None:
    profile = CalibrationProfile(
        model_id="auraface_v1",
        logistic_midpoint_z=3.0,
        logistic_slope=0.85,
    )
    assert calibrated_likeness_pct(3.0, profile) == pytest.approx(50.0, abs=1e-9)

    zs = np.linspace(-10.0, 20.0, 61)
    pcts = [calibrated_likeness_pct(float(z), profile) for z in zs]
    assert all(0.0 < p < 100.0 for p in pcts)
    assert all(p1 < p2 for p1, p2 in zip(pcts, pcts[1:], strict=False))

    # Extreme z-scores remain finite and strictly inside (0, 100).
    low_extreme = calibrated_likeness_pct(-1e6, profile)
    high_extreme = calibrated_likeness_pct(1e6, profile)
    assert 0.0 < low_extreme < 100.0
    assert 0.0 < high_extreme < 100.0
    assert low_extreme < high_extreme

    with pytest.raises(ValueError, match="Non-finite"):
        calibrated_likeness_pct(float("nan"), profile)


def test_relative_shares_pct_sum_to_100_and_overflow_safety() -> None:
    assert relative_shares_pct([2.5], temperature=1.0) == pytest.approx([100.0], abs=1e-6)

    uniform = relative_shares_pct([1.0, 1.0, 1.0], temperature=0.5)
    assert sum(uniform) == pytest.approx(100.0, abs=1e-6)
    assert all(u == pytest.approx(100.0 / 3.0, abs=1e-6) for u in uniform)

    shares = relative_shares_pct([-2.0, 0.5, 3.0, 4.2], temperature=0.7)
    assert sum(shares) == pytest.approx(100.0, abs=1e-6)
    assert all(0.0 <= s <= 100.0 for s in shares)
    assert shares == sorted(shares)

    # Extreme z-scores and tiny temperature should not overflow to NaN.
    extreme = relative_shares_pct([-1e6, 0.0, 1e6], temperature=1e-6)
    assert all(math.isfinite(s) for s in extreme)
    assert sum(extreme) == pytest.approx(100.0, abs=1e-6)
    assert extreme[2] == pytest.approx(100.0, abs=1e-6)

    tiny_temp = relative_shares_pct([1.0, 2.0], temperature=1e-300)
    assert all(math.isfinite(s) for s in tiny_temp)
    assert sum(tiny_temp) == pytest.approx(100.0, abs=1e-6)
    assert tiny_temp == pytest.approx([0.0, 100.0], abs=1e-6)

    with pytest.raises(ValueError, match="non-empty"):
        relative_shares_pct([], temperature=1.0)
    with pytest.raises(ValueError, match="temperature"):
        relative_shares_pct([1.0, 2.0], temperature=0.0)
    with pytest.raises(ValueError, match="temperature"):
        relative_shares_pct([1.0, 2.0], temperature=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        relative_shares_pct([1.0, float("nan")], temperature=1.0)


def test_score_relatives_bands_for_1_2_and_3_relatives() -> None:
    profile = CalibrationProfile(
        model_id="auraface_v1",
        mu_unrel=0.0,
        sigma_unrel=0.1,
        balanced_delta_z=0.5,
        low_match_min_z=1.5,
    )

    subject = _make_person_embedding("s1", "Subject 1", _basis(0), warnings=("subject_warn",))
    strong = _make_person_embedding("r1", "Mom", 0.5 * _basis(0) + 0.866 * _basis(1), ("mom_warn",))
    close = _make_person_embedding("r2", "Dad", 0.48 * _basis(0) + 0.877 * _basis(2))
    weak = _make_person_embedding("r3", "Uncle", _basis(3))

    # 1 relative above threshold -> winner, never balanced.
    one_res = score_relatives(subject, [strong], profile)
    assert one_res.subject_id == "s1"
    assert one_res.subject_label == "Subject 1"
    assert one_res.is_balanced is False
    assert one_res.is_low_overall_match is False
    assert one_res.winner_label == "Mom"
    assert one_res.scores[0].relative_share_pct == pytest.approx(100.0, abs=1e-6)

    # 1 relative below threshold -> low overall match, no winner.
    one_low = score_relatives(subject, [weak], profile)
    assert one_low.is_balanced is False
    assert one_low.is_low_overall_match is True
    assert one_low.winner_label is None

    # 2 relatives with close z-scores -> balanced, no winner.
    two_bal = score_relatives(subject, [strong, close], profile)
    assert two_bal.is_balanced is True
    assert two_bal.is_low_overall_match is False
    assert two_bal.winner_label is None
    assert sum(s.relative_share_pct for s in two_bal.scores) == pytest.approx(100.0, abs=1e-6)

    # 3+ relatives with clear winner & warning propagation.
    aunt = _make_person_embedding("r4", "Aunt", _basis(4))
    three_res = score_relatives(subject, [strong, weak, aunt], profile)
    assert three_res.is_balanced is False
    assert three_res.is_low_overall_match is False
    assert three_res.winner_label == "Mom"
    assert sum(s.relative_share_pct for s in three_res.scores) == pytest.approx(100.0, abs=1e-6)
    assert "subject_warn" in three_res.warnings
    assert "mom_warn" in three_res.warnings

    # 3+ relatives with exact delta == balanced_delta_z -> NOT balanced.
    exact_a = _make_person_embedding(
        "a", "A", 0.30 * _basis(0) + math.sqrt(1 - 0.30**2) * _basis(1)
    )
    exact_b = _make_person_embedding(
        "b", "B", 0.25 * _basis(0) + math.sqrt(1 - 0.25**2) * _basis(2)
    )
    exact_res = score_relatives(subject, [exact_a, exact_b], profile)
    assert exact_res.is_balanced is False
    assert exact_res.winner_label == "A"

    with pytest.raises(ValueError, match="At least one relative"):
        score_relatives(subject, [], profile)


# ---------------------------------------------------------------------------
# Calibration profile fitting & JSON I/O
# ---------------------------------------------------------------------------


def test_fit_unrelated_baseline_and_json_round_trip(tmp_path: Path) -> None:
    base = default_calibration_profile("auraface_v1").model_copy(
        update={"logistic_midpoint_z": 2.75, "softmax_temperature": 0.9}
    )
    # Constant cosines trigger MIN_SIGMA_UNREL floor.
    constant = fit_unrelated_baseline("auraface_v1", np.full(50, 0.03), base_profile=base)
    assert constant.mu_unrel == pytest.approx(0.03, abs=1e-9)
    assert constant.sigma_unrel == pytest.approx(MIN_SIGMA_UNREL, abs=1e-12)
    assert constant.num_pairs == 50
    assert constant.logistic_midpoint_z == pytest.approx(2.75)
    assert constant.softmax_temperature == pytest.approx(0.9)

    saved_path = save_calibration_profile(constant, calibration_dir=tmp_path)
    assert saved_path == calibration_path_for("auraface_v1", calibration_dir=tmp_path)
    loaded = load_calibration_profile("auraface_v1", calibration_dir=tmp_path)
    assert loaded == constant

    fallback = load_calibration_profile("nonexistent", calibration_dir=tmp_path)
    assert fallback == default_calibration_profile("nonexistent")

    with pytest.raises(ValueError, match="non-empty"):
        fit_unrelated_baseline("auraface_v1", np.array([]))
    with pytest.raises(ValueError, match="finite"):
        fit_unrelated_baseline("auraface_v1", np.array([0.1, float("nan")]))

    # Corrupted JSON with NaN must be rejected on load.
    bad_path = tmp_path / "bad_model.json"
    bad_path.write_text(
        '{"model_id": "bad_model", "mu_unrel": NaN, "sigma_unrel": 0.1}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite"):
        load_calibration_profile("bad_model", calibration_dir=tmp_path)


# ---------------------------------------------------------------------------
# scripts/calibrate_lfw.py
# ---------------------------------------------------------------------------


def test_to_uint8_rgb_handles_float01_float255_and_uint8() -> None:
    u8 = np.full((16, 16, 3), 120, dtype=np.uint8)
    np.testing.assert_array_equal(calibrate_lfw.to_uint8_rgb(u8), u8)

    f01 = np.full((16, 16, 3), 0.5, dtype=np.float32)
    out01 = calibrate_lfw.to_uint8_rgb(f01)
    assert out01.dtype == np.uint8
    assert int(out01[0, 0, 0]) == 128

    f255 = np.full((16, 16, 3), 200.4, dtype=np.float32)
    out255 = calibrate_lfw.to_uint8_rgb(f255)
    assert out255.dtype == np.uint8
    assert int(out255[0, 0, 0]) == 200

    i16 = np.full((16, 16, 3), 300, dtype=np.int16)
    out_i16 = calibrate_lfw.to_uint8_rgb(i16)
    assert out_i16.dtype == np.uint8
    assert int(out_i16[0, 0, 0]) == 255

    with pytest.raises(ValueError, match="shape"):
        calibrate_lfw.to_uint8_rgb(np.zeros((16, 16), dtype=np.uint8))
    with pytest.raises(ValueError, match="non-finite"):
        calibrate_lfw.to_uint8_rgb(np.full((4, 4, 3), np.nan, dtype=np.float32))


def test_calibrate_from_dataset_offline_caching_and_sanity_check(tmp_path: Path) -> None:
    # 4 identities, 3 images each (tags 0..11), tag 11 returns 0 faces.
    images = [make_tagged_rgb(tag, width=128, height=128) for tag in range(12)]
    targets = [idx // 3 for idx in range(12)]

    vectors: dict[int, np.ndarray] = {}
    for idx in range(12):
        person = idx // 3
        noise = 0.05 * _basis(10 + idx)
        vectors[idx] = l2_normalize(_basis(person) + noise)

    detector = _CountingDetector(zero_face_tags={11})
    embedder = _CountingEmbedder(vectors, model_id="auraface_v1")

    report = calibrate_lfw.calibrate_from_dataset(
        model_id="auraface_v1",
        images=images,
        targets=targets,
        detector=detector,
        embedder=embedder,
        num_pairs=20,
        same_pairs=8,
        seed=42,
    )
    assert report.profile.model_id == "auraface_v1"
    assert report.profile.num_pairs == 20
    assert report.same_cosines.size == 8
    assert report.same_mean > 0.90
    assert report.profile.mu_unrel < 0.10
    assert report.rgb_sanity_ok is True
    assert all(count == 1 for count in detector.calls.values())
    assert all(count == 1 for count in embedder.calls.values())

    # Deterministic repeatability with same seed.
    report_2 = calibrate_lfw.calibrate_from_dataset(
        model_id="auraface_v1",
        images=images,
        targets=targets,
        detector=_CountingDetector(zero_face_tags={11}),
        embedder=_CountingEmbedder(vectors, model_id="auraface_v1"),
        num_pairs=20,
        same_pairs=8,
        seed=42,
    )
    assert report_2.profile == report.profile

    saved = save_calibration_profile(report.profile, calibration_dir=tmp_path)
    text = calibrate_lfw.format_report(report, saved)
    assert "RGB/BGR sanity check: PASS" in text

    # Inverted/broken channel order -> same_mean <= 0.50 triggers WARNING.
    broken_vectors = {idx: _basis(idx) for idx in range(12)}
    broken = calibrate_lfw.calibrate_from_dataset(
        model_id="buffalo_l",
        images=images,
        targets=targets,
        detector=_CountingDetector(),
        embedder=_CountingEmbedder(broken_vectors, model_id="buffalo_l"),
        num_pairs=15,
        same_pairs=6,
        seed=7,
    )
    assert broken.rgb_sanity_ok is False
    assert "WARNING: RGB/BGR sanity check FAILED" in calibrate_lfw.format_report(
        broken, tmp_path / "buffalo_l.json"
    )

    with pytest.raises(RuntimeError, match="No valid unrelated"):
        calibrate_lfw.calibrate_from_dataset(
            model_id="auraface_v1",
            images=images[:4],
            targets=targets[:4],
            detector=_CountingDetector(zero_face_tags={0, 1, 2, 3}),
            embedder=_CountingEmbedder(vectors),
            num_pairs=5,
            same_pairs=2,
        )


def test_calibrate_lfw_parser_defaults() -> None:
    args = calibrate_lfw.build_parser().parse_args([])
    assert args.model == "auraface_v1"
    assert args.num_pairs == 1000
    assert args.same_pairs == 200
    assert args.seed == 42
    assert args.data_home == Path(".cache/lfw")


def test_load_lfw_dataset_passes_slice_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sklearn.datasets

    captured: dict[str, object] = {}

    class _DummyLFW:
        images = np.zeros((2, 250, 250, 3), dtype=np.float32)
        target = np.array([0, 1])

    def _fake_fetch_lfw_people(**kwargs: object) -> _DummyLFW:
        captured.update(kwargs)
        return _DummyLFW()

    monkeypatch.setattr(sklearn.datasets, "fetch_lfw_people", _fake_fetch_lfw_people)

    data_home = tmp_path / "lfw_cache"
    images, targets = calibrate_lfw.load_lfw_dataset(data_home=data_home)

    assert data_home.is_dir()
    assert images.shape == (2, 250, 250, 3)
    assert targets.tolist() == [0, 1]
    assert captured["data_home"] == str(data_home)
    assert captured["min_faces_per_person"] == 2
    assert captured["color"] is True
    assert captured["resize"] == 1.0
    assert "slice_" in captured and captured["slice_"] is None


# ---------------------------------------------------------------------------
# scripts/eval_families.py
# ---------------------------------------------------------------------------


def test_eval_families_no_args_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    eval_families.main([])
    out = capsys.readouterr().out
    assert "--families-dir" in out
    assert "--kinfacew-dir" in out


def test_eval_families_local_folders_offline(tmp_path: Path) -> None:
    families_root = tmp_path / "families"
    # Family 1: valid with both subject_* and child_* default prefixes plus 2 relatives.
    _save_tagged_image(families_root / "smith" / "Mom" / "m1.jpg", tag=10, size=(256, 256))
    _save_tagged_image(families_root / "smith" / "Dad" / "d1.png", tag=20, size=(256, 256))
    _save_tagged_image(families_root / "smith" / "subject_1" / "s1.webp", tag=30, size=(256, 256))
    _save_tagged_image(families_root / "smith" / "ChildTwo" / "c2.jpeg", tag=40, size=(256, 256))
    # Family 2: incomplete (missing relatives) should be skipped.
    _save_tagged_image(
        families_root / "incomplete" / "subject_only" / "s1.png", tag=50, size=(256, 256)
    )

    mom_v = _basis(0)
    dad_v = _basis(1)

    class _ToleranceEmbedder:
        model_id = "auraface_v1"

        def embed(self, aligned_rgb_112: np.ndarray) -> np.ndarray:
            tag = int(aligned_rgb_112[56, 56, 0])
            if abs(tag - 10) <= 2:
                return mom_v
            if abs(tag - 20) <= 2:
                return dad_v
            if abs(tag - 30) <= 2:
                return l2_normalize(0.9 * mom_v + 0.1 * dad_v)
            return l2_normalize(0.1 * mom_v + 0.9 * dad_v)

    profile = CalibrationProfile(
        model_id="auraface_v1",
        mu_unrel=0.0,
        sigma_unrel=0.1,
        balanced_delta_z=0.5,
        low_match_min_z=1.5,
    )
    pipeline = FamilySimilarityPipeline(FakeDetector(), _ToleranceEmbedder(), calibration=profile)
    summaries = eval_families.evaluate_families(families_root, pipeline)

    assert len(summaries) == 1
    assert summaries[0].family_name == "smith"
    results_by_subject = {r.subject_label: r for r in summaries[0].results}
    assert results_by_subject["subject_1"].winner_label == "Mom"
    assert results_by_subject["ChildTwo"].winner_label == "Dad"

    formatted = eval_families.format_family_summaries(summaries)
    assert "Family: smith" in formatted
    assert "Subject: subject_1" in formatted
    assert "Subject: ChildTwo" in formatted
    assert "Closest: Mom" in formatted
    assert "Closest: Dad" in formatted


def test_eval_families_subject_prefix_parsing_and_override(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert eval_families.parse_subject_prefixes(None) == ("subject", "child")

    args = eval_families.build_parser().parse_args(
        ["--subject-prefix", "Target,Person", "--subject-prefix", "target"]
    )
    assert eval_families.parse_subject_prefixes(args.subject_prefix) == ("target", "person")

    with pytest.raises(ValueError, match="subject-prefix"):
        eval_families.parse_subject_prefixes([" ,  "])

    families_root = tmp_path / "families"
    _save_tagged_image(families_root / "fam" / "target_me" / "t1.png", tag=10, size=(256, 256))
    _save_tagged_image(families_root / "fam" / "sibling" / "s1.png", tag=20, size=(256, 256))
    _save_tagged_image(families_root / "fam" / "grandma" / "g1.png", tag=30, size=(256, 256))

    pipeline = FamilySimilarityPipeline(
        FakeDetector(),
        _CountingEmbedder({10: _basis(0), 20: _basis(0), 30: _basis(1)}),
        calibration=CalibrationProfile(
            model_id="auraface_v1",
            mu_unrel=0.0,
            sigma_unrel=0.1,
            balanced_delta_z=0.5,
            low_match_min_z=1.5,
        ),
    )
    summaries = eval_families.evaluate_families(
        families_root,
        pipeline,
        subject_prefixes=("target",),
    )
    assert len(summaries) == 1
    assert len(summaries[0].results) == 1
    res = summaries[0].results[0]
    assert res.subject_label == "target_me"
    assert res.winner_label == "sibling"
    assert {s.label for s in res.scores} == {"sibling", "grandma"}

    with pytest.raises(ValueError, match="subject prefix"):
        eval_families.discover_families(families_root, subject_prefixes=("  ",))

    with pytest.raises(SystemExit) as exc_info:
        eval_families.main(
            ["--families-dir", str(families_root), "--subject-prefix", ","]
        )
    assert exc_info.value.code == 2
    assert "subject-prefix" in capsys.readouterr().err


def test_eval_families_kinfacew_synthetic_mat(tmp_path: Path) -> None:
    kin_root = tmp_path / "kinfacew"
    meta_dir = kin_root / "meta_data"
    meta_dir.mkdir(parents=True)

    # Create synthetic PNGs (lossless) so pixel tags are exact.
    tag_vectors: dict[int, np.ndarray] = {}
    next_tag = 10

    for rel, mat_name, subdir in eval_families.KINFACEW_RELATIONS:
        img_dir = kin_root / "images" / subdir
        img_dir.mkdir(parents=True)

        rows = []
        # Positive pair 1 (kin=1) with strong similarity; F-S slightly higher than F-D.
        t1, t2 = next_tag, next_tag + 1
        next_tag += 2
        _save_tagged_image(img_dir / "p1_a.png", t1)
        _save_tagged_image(img_dir / "p1_b.png", t2)
        base = _basis(0)
        sim_weight = 0.9 if rel in ("F-S", "M-D") else 0.7
        tag_vectors[t1] = base
        tag_vectors[t2] = l2_normalize(sim_weight * base + math.sqrt(1 - sim_weight**2) * _basis(1))
        rows.append([1, 1, "p1_a.png", "p1_b.png"])

        # Negative pair (kin=0) orthogonal.
        t3, t4 = next_tag, next_tag + 1
        next_tag += 2
        _save_tagged_image(img_dir / "n1_a.png", t3)
        _save_tagged_image(img_dir / "n1_b.png", t4)
        tag_vectors[t3] = _basis(2)
        tag_vectors[t4] = _basis(3)
        rows.append([1, 0, "n1_a.png", "n1_b.png"])

        # Pair with missing/0-face image should be skipped.
        t5 = next_tag
        next_tag += 1
        _save_tagged_image(img_dir / "skip_a.png", 250)
        _save_tagged_image(img_dir / "skip_b.png", t5)
        tag_vectors[t5] = _basis(4)
        rows.append([1, 1, "skip_a.png", "skip_b.png"])

        pairs_obj = np.array(rows, dtype=object)
        savemat(str(meta_dir / mat_name), {"pairs": pairs_obj})

    results = eval_families.evaluate_kinfacew(
        kin_root,
        detector=_CountingDetector(zero_face_tags={250}),
        embedder=_CountingEmbedder(tag_vectors),
    )
    assert len(results) == 4
    by_rel = {r.relation: r for r in results}
    for rel in ("F-D", "F-S", "M-D", "M-S"):
        r = by_rel[rel]
        assert r.num_pos == 1
        assert r.num_neg == 1
        assert r.num_skipped == 1
        assert r.roc_auc == pytest.approx(1.0, abs=1e-9)
        assert r.neg_mean == pytest.approx(0.0, abs=1e-6)

    assert by_rel["F-S"].pos_mean > by_rel["F-D"].pos_mean
    assert by_rel["M-D"].pos_mean > by_rel["M-S"].pos_mean

    formatted = eval_families.format_kinfacew_results(results)
    assert "Same-sex skew (F-S - F-D pos mean): +0.2000" in formatted
    assert "Same-sex skew (M-D - M-S pos mean): +0.2000" in formatted

    # Missing 'pairs' key raises KeyError.
    savemat(str(meta_dir / "bad_pairs.mat"), {"wrong_key": np.zeros((2, 2))})
    with pytest.raises(KeyError, match="pairs"):
        eval_families.load_kinfacew_pairs(kin_root, "bad_pairs.mat", "father-dau")


def test_mean_pairwise_cosine_eliminates_multi_photo_inflation() -> None:
    subject_vec = _basis(0)
    parent_a_single = l2_normalize(0.20 * _basis(0) + math.sqrt(1 - 0.20**2) * _basis(1))
    # 5 photos of Parent B with identical cosine 0.20 to subject and orthogonal intra-person spread.
    parent_b_photos = tuple(
        l2_normalize(0.20 * _basis(0) + math.sqrt(1 - 0.20**2) * _basis(10 + i))
        for i in range(5)
    )
    assert mean_pairwise_cosine([subject_vec], [parent_a_single]) == pytest.approx(0.20, abs=1e-6)
    assert mean_pairwise_cosine([subject_vec], parent_b_photos) == pytest.approx(0.20, abs=1e-6)

    profile = CalibrationProfile(model_id="auraface_v1", mu_unrel=0.0, sigma_unrel=0.1)
    subject_emb = PersonEmbedding(
        person_id="s",
        label="Subject",
        embedding=subject_vec,
        num_photos_used=1,
        num_photos_input=1,
        warnings=(),
        aligned_crops=(),
        photo_embeddings=(subject_vec,),
    )
    rel_a = PersonEmbedding(
        person_id="a",
        label="Parent A",
        embedding=parent_a_single,
        num_photos_used=1,
        num_photos_input=1,
        warnings=(),
        aligned_crops=(),
        photo_embeddings=(parent_a_single,),
    )
    rel_b = PersonEmbedding(
        person_id="b",
        label="Parent B",
        embedding=aggregate_embeddings(parent_b_photos),
        num_photos_used=5,
        num_photos_input=5,
        warnings=(),
        aligned_crops=(),
        photo_embeddings=parent_b_photos,
    )
    res = score_relatives(subject_emb, [rel_a, rel_b], profile)
    assert res.scores[0].raw_cosine == pytest.approx(0.20, abs=1e-6)
    assert res.scores[1].raw_cosine == pytest.approx(0.20, abs=1e-6)
    assert res.scores[0].relative_share_pct == pytest.approx(50.0, abs=1e-6)
    assert res.scores[1].relative_share_pct == pytest.approx(50.0, abs=1e-6)


def test_calibration_dir_absolute_mismatch_and_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # DEFAULT_CALIBRATION_DIR must stay valid when cwd changes.
    monkeypatch.chdir(tmp_path)
    assert DEFAULT_CALIBRATION_DIR.is_absolute()
    assert (DEFAULT_CALIBRATION_DIR / "auraface_v1.json").is_file()

    # Missing profile emits UserWarning.
    with pytest.warns(UserWarning, match="Calibration profile not found"):
        fb = load_calibration_profile("missing_model", calibration_dir=tmp_path)
    assert fb.num_pairs == 0

    # Wrong model_id inside JSON must raise ValueError.
    mismatched = tmp_path / "auraface_v1.json"
    mismatched.write_text(
        CalibrationProfile(model_id="buffalo_l").model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="model_id mismatch"):
        load_calibration_profile("auraface_v1", calibration_dir=tmp_path)


def test_eval_families_exif_rotation_and_error_resilience(tmp_path: Path) -> None:
    # Create asymmetric image (wide red top bar on blue background) with EXIF rotate=6 (90° CW).
    arr = np.zeros((40, 80, 3), dtype=np.uint8)
    arr[:10, :, 0] = 255  # top strip red
    exif = Image.Exif()
    exif[274] = 6  # Orientation: Rotate 90 CW
    rotated_path = tmp_path / "rotated.png"
    Image.fromarray(arr, mode="RGB").save(rotated_path, exif=exif.tobytes())

    loaded = eval_families.load_image_rgb(rotated_path)
    assert loaded.shape == (80, 40, 3)

    # Corrupt file and faceless family should not abort valid families.
    fam_root = tmp_path / "families"
    _save_tagged_image(fam_root / "fam_bad" / "Mom" / "m1.png", tag=250)
    _save_tagged_image(fam_root / "fam_bad" / "child_1" / "c1.png", tag=250)
    _save_tagged_image(fam_root / "fam_good" / "Mom" / "m1.png", tag=10)
    (fam_root / "fam_good" / "Mom" / "corrupt.jpg").write_bytes(b"not-an-image")
    _save_tagged_image(fam_root / "fam_good" / "child_1" / "c1.png", tag=10)

    pipeline = FamilySimilarityPipeline(
        detector=_CountingDetector(zero_face_tags={250}),
        embedder=_CountingEmbedder({10: _basis(0)}),
    )
    summaries = eval_families.evaluate_families(fam_root, pipeline)
    assert [s.family_name for s in summaries] == ["fam_good"]


def test_calibrate_lfw_refuses_overwrite_on_failure_and_preserves_custom_slope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cal_dir = tmp_path / "cal"
    cal_dir.mkdir()
    existing = CalibrationProfile(
        model_id="auraface_v1",
        mu_unrel=0.05,
        sigma_unrel=0.06,
        logistic_slope=1.25,
        num_pairs=500,
    )
    saved_path = save_calibration_profile(existing, calibration_dir=cal_dir)
    original_text = saved_path.read_text(encoding="utf-8")

    images = [make_tagged_rgb(tag, width=128, height=128) for tag in range(12)]
    targets = np.array([idx // 3 for idx in range(12)])
    monkeypatch.setattr(calibrate_lfw, "load_lfw_dataset", lambda data_home: (images, targets))
    monkeypatch.setattr(
        calibrate_lfw, "create_detector", lambda model_id, cache_dir: _CountingDetector()
    )

    # Broken embedder (orthogonal same-person vectors) -> sanity fails -> exit 1, file untouched.
    monkeypatch.setattr(
        calibrate_lfw,
        "create_embedder",
        lambda model_id, cache_dir: _CountingEmbedder({i: _basis(i) for i in range(12)}),
    )
    rc_fail = calibrate_lfw.main(
        [
            "--model",
            "auraface_v1",
            "--num-pairs",
            "10",
            "--same-pairs",
            "4",
            "--calibration-dir",
            str(cal_dir),
            "--data-home",
            str(tmp_path / "lfw"),
        ]
    )
    assert rc_fail == 1
    assert saved_path.read_text(encoding="utf-8") == original_text

    # Requesting more unrelated pairs than possible raises RuntimeError.
    with pytest.raises(RuntimeError, match="Insufficient unrelated"):
        calibrate_lfw.calibrate_from_dataset(
            model_id="auraface_v1",
            images=images[:2],
            targets=[0, 1],
            detector=_CountingDetector(),
            embedder=_CountingEmbedder({0: _basis(0), 1: _basis(1)}),
            num_pairs=10,
            same_pairs=0,
        )

    # Good embedder preserves custom logistic_slope when overwriting.
    good_vecs = {
        idx: l2_normalize(_basis(idx // 3) + 0.05 * _basis(10 + idx)) for idx in range(12)
    }
    monkeypatch.setattr(
        calibrate_lfw,
        "create_embedder",
        lambda model_id, cache_dir: _CountingEmbedder(good_vecs),
    )
    rc_ok = calibrate_lfw.main(
        [
            "--model",
            "auraface_v1",
            "--num-pairs",
            "10",
            "--same-pairs",
            "4",
            "--calibration-dir",
            str(cal_dir),
            "--data-home",
            str(tmp_path / "lfw"),
        ]
    )
    assert rc_ok == 0
    reloaded = load_calibration_profile("auraface_v1", calibration_dir=cal_dir)
    assert reloaded.logistic_slope == pytest.approx(1.25)
    assert reloaded.num_pairs == 10


def test_calibrate_lfw_zero_same_pairs_and_mismatched_existing_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    images = [make_tagged_rgb(tag, width=128, height=128) for tag in range(4)]
    targets = np.array([0, 1, 2, 3])  # 1 photo per identity -> 0 same-person pairs possible
    vecs = {i: _basis(i) for i in range(4)}

    # 1. same_pairs=0 -> sanity passes, report says "0 requested".
    report_req0 = calibrate_lfw.calibrate_from_dataset(
        model_id="auraface_v1",
        images=images,
        targets=targets,
        detector=_CountingDetector(),
        embedder=_CountingEmbedder(vecs),
        num_pairs=4,
        same_pairs=0,
        seed=1,
    )
    assert report_req0.rgb_sanity_ok is True
    assert "skipped (0 requested)" in calibrate_lfw.format_report(
        report_req0, tmp_path / "auraface_v1.json"
    )

    # 2. same_pairs=4 requested but 0 sampled -> sanity FAILS.
    report_sampled0 = calibrate_lfw.calibrate_from_dataset(
        model_id="auraface_v1",
        images=images,
        targets=targets,
        detector=_CountingDetector(),
        embedder=_CountingEmbedder(vecs),
        num_pairs=4,
        same_pairs=4,
        seed=1,
    )
    assert report_sampled0.rgb_sanity_ok is False
    text_fail = calibrate_lfw.format_report(report_sampled0, None)
    assert "NOT SAVED" in text_fail
    assert "0 same-person pairs sampled" in text_fail

    # 3. Existing profile with wrong model_id exits 1 with friendly stderr error.
    cal_dir = tmp_path / "cal_bad"
    cal_dir.mkdir()
    (cal_dir / "auraface_v1.json").write_text(
        CalibrationProfile(model_id="buffalo_l").model_dump_json(),
        encoding="utf-8",
    )
    monkeypatch.setattr(calibrate_lfw, "load_lfw_dataset", lambda data_home: (images, targets))
    monkeypatch.setattr(
        calibrate_lfw, "create_detector", lambda model_id, cache_dir: _CountingDetector()
    )
    monkeypatch.setattr(
        calibrate_lfw, "create_embedder", lambda model_id, cache_dir: _CountingEmbedder(vecs)
    )
    rc_mismatch = calibrate_lfw.main(
        [
            "--model",
            "auraface_v1",
            "--num-pairs",
            "4",
            "--same-pairs",
            "0",
            "--calibration-dir",
            str(cal_dir),
            "--data-home",
            str(tmp_path / "lfw"),
        ]
    )
    assert rc_mismatch == 1
    assert "model_id mismatch" in capsys.readouterr().err
