"""End-to-end ONNX integration, RGB/BGR sanity, calibration, and privacy tests.

These tests require downloaded ONNX model packs in `.cache/models/`, LFW images
in `.cache/lfw/`, and generated calibration JSONs in `calibration/`. Run with:

    uv run pytest -m integration
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sklearn.datasets import fetch_lfw_people

from face_roots.config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CALIBRATION_DIR,
    EMBEDDING_DIM,
    MODEL_SPECS,
)
from face_roots.models.align import align_face_112
from face_roots.models.registry import create_detector, create_embedder, ensure_model_files
from face_roots.pipeline import FamilySimilarityPipeline
from face_roots.scoring.calibration import calibration_path_for, load_calibration_profile
from face_roots.scoring.metrics import cosine_similarity
from face_roots.types import PersonInput

pytestmark = pytest.mark.integration

MODEL_IDS = ("auraface_v1", "buffalo_l")
DEFAULT_LFW_HOME = Path(".cache/lfw")
SAME_PAIR_TARGET = 200
UNRELATED_PAIR_TARGET = 500
MIN_CALIBRATION_PAIRS = 500


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an LFW image array to (H, W, 3) uint8 RGB."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    arr_f = arr.astype(np.float32, copy=False)
    if float(np.nanmax(arr_f)) <= 1.0 + 1e-6:
        arr_f = arr_f * 255.0
    return np.ascontiguousarray(np.clip(np.rint(arr_f), 0.0, 255.0).astype(np.uint8))


def _load_lfw_by_person(
    data_home: Path = DEFAULT_LFW_HOME,
) -> dict[str, list[Path | np.ndarray]]:
    """Index LFW identities with >= 2 full 250x250 images.

    Reads already-extracted JPEGs lazily from ``lfw_home/lfw_funneled`` when present
    to avoid allocating a multi-gigabyte float32 array in RAM during pytest.
    """
    funneled_dir = data_home / "lfw_home" / "lfw_funneled"
    if not funneled_dir.is_dir():
        lfw = fetch_lfw_people(
            data_home=str(data_home),
            min_faces_per_person=2,
            color=True,
            resize=1.0,
            slice_=None,
            download_if_missing=True,
        )
        by_person: dict[str, list[Path | np.ndarray]] = {}
        for img, label in zip(lfw.images, lfw.target.tolist(), strict=True):
            by_person.setdefault(str(label), []).append(img)
        return {k: v for k, v in by_person.items() if len(v) >= 2}

    by_person_paths: dict[str, list[Path | np.ndarray]] = {}
    for person_dir in sorted(funneled_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        photos = sorted(person_dir.glob("*.jpg"))
        if len(photos) >= 2:
            by_person_paths[person_dir.name] = list(photos)
    return by_person_paths


def _load_item_rgb(item: Path | np.ndarray) -> np.ndarray:
    """Decode a lazy LFW path or convert an array to contiguous uint8 RGB."""
    if isinstance(item, Path):
        with Image.open(item) as img:
            return np.ascontiguousarray(img.convert("RGB"), dtype=np.uint8)
    return _to_uint8_rgb(item)


@pytest.fixture(scope="module")
def lfw_by_person() -> dict[str, list[Path | np.ndarray]]:
    """Load LFW people with at least 2 full-frame photos per identity."""
    return _load_lfw_by_person(DEFAULT_LFW_HOME)


@pytest.fixture(scope="module")
def model_bundles() -> dict[str, tuple[object, object]]:
    """Load real ONNX detector and embedder once per model for the test module."""
    bundles: dict[str, tuple[object, object]] = {}
    for model_id in MODEL_IDS:
        det_path, emb_path = ensure_model_files(model_id, cache_dir=DEFAULT_CACHE_DIR)
        assert det_path.exists() and det_path.stat().st_size > 0
        assert emb_path.exists() and emb_path.stat().st_size > 0
        detector = create_detector(model_id, cache_dir=DEFAULT_CACHE_DIR)
        embedder = create_embedder(model_id, cache_dir=DEFAULT_CACHE_DIR)
        bundles[model_id] = (detector, embedder)
    return bundles


def _sample_lfw_pair_cosines(
    by_person: dict[str, list[Path | np.ndarray]],
    detector: object,
    embedder: object,
    num_same: int = SAME_PAIR_TARGET,
    num_unrelated: int = UNRELATED_PAIR_TARGET,
    seed: int = 42,
) -> tuple[list[float], list[float], list[np.ndarray]]:
    """Sample deterministic same-person and unrelated LFW cosines via real ONNX."""
    rng = np.random.default_rng(seed)
    multi_persons = sorted(label for label, items in by_person.items() if len(items) >= 2)
    assert len(multi_persons) >= 50, "LFW dataset does not contain enough multi-image people"

    embedding_cache: dict[tuple[str, int], np.ndarray | None] = {}

    def _get_embedding(person: str, idx: int) -> np.ndarray | None:
        key = (person, idx)
        if key in embedding_cache:
            return embedding_cache[key]
        img_rgb = _load_item_rgb(by_person[person][idx])
        faces = detector.detect(img_rgb)
        if not faces:
            embedding_cache[key] = None
            return None
        largest = max(faces, key=lambda f: f.area)
        crop = align_face_112(img_rgb, largest.landmarks_5)
        emb = embedder.embed(crop)
        embedding_cache[key] = emb
        return emb

    same_cosines: list[float] = []
    shuffled_persons = list(multi_persons)
    rng.shuffle(shuffled_persons)
    for person in shuffled_persons:
        if len(same_cosines) >= num_same:
            break
        idxs = list(range(len(by_person[person])))
        rng.shuffle(idxs)
        emb_a = None
        emb_b = None
        for idx in idxs:
            emb = _get_embedding(person, idx)
            if emb is None:
                continue
            if emb_a is None:
                emb_a = emb
            else:
                emb_b = emb
                break
        if emb_a is not None and emb_b is not None:
            same_cosines.append(cosine_similarity(emb_a, emb_b))

    unrelated_cosines: list[float] = []
    attempts = 0
    max_attempts = num_unrelated * 10
    while len(unrelated_cosines) < num_unrelated and attempts < max_attempts:
        attempts += 1
        pa, pb = rng.choice(multi_persons, size=2, replace=False)
        pa_s, pb_s = str(pa), str(pb)
        idx_a = int(rng.integers(0, len(by_person[pa_s])))
        idx_b = int(rng.integers(0, len(by_person[pb_s])))
        emb_a = _get_embedding(pa_s, idx_a)
        emb_b = _get_embedding(pb_s, idx_b)
        if emb_a is not None and emb_b is not None:
            unrelated_cosines.append(cosine_similarity(emb_a, emb_b))

    valid_embeddings = [emb for emb in embedding_cache.values() if emb is not None]
    return same_cosines, unrelated_cosines, valid_embeddings


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_calibration_profile_exists_and_valid(model_id: str) -> None:
    path = calibration_path_for(model_id, calibration_dir=DEFAULT_CALIBRATION_DIR)
    assert path.exists(), f"Missing calibration profile: {path}"
    profile = load_calibration_profile(model_id, calibration_dir=DEFAULT_CALIBRATION_DIR)
    assert profile.model_id == model_id
    assert profile.num_pairs >= MIN_CALIBRATION_PAIRS
    assert np.isfinite(profile.mu_unrel)
    assert np.isfinite(profile.sigma_unrel) and profile.sigma_unrel > 0.0


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_real_onnx_embedding_contract_and_lfw_rgb_sanity(
    model_id: str,
    lfw_by_person: dict[str, list[Path | np.ndarray]],
    model_bundles: dict[str, tuple[object, object]],
) -> None:
    detector, embedder = model_bundles[model_id]
    assert embedder.model_id == model_id
    assert model_id in MODEL_SPECS

    same_cosines, unrelated_cosines, embeddings = _sample_lfw_pair_cosines(
        by_person=lfw_by_person,
        detector=detector,
        embedder=embedder,
    )

    assert len(same_cosines) >= 100
    assert len(unrelated_cosines) >= 400
    assert len(embeddings) >= 100

    for emb in embeddings:
        assert emb.shape == (EMBEDDING_DIM,)
        assert emb.dtype == np.float32
        assert np.all(np.isfinite(emb))
        assert float(np.linalg.norm(emb)) == pytest.approx(1.0, abs=1e-5)

    same_mean = float(np.mean(same_cosines))
    unrelated_mean = float(np.mean(unrelated_cosines))
    assert same_mean > 0.50, (
        f"{model_id} same-person mean cosine too low ({same_mean:.4f} <= 0.50); "
        "check RGB/BGR channel order, alignment, or normalization."
    )
    assert -0.10 <= unrelated_mean <= 0.15, (
        f"{model_id} unrelated mean cosine out of expected range ({unrelated_mean:.4f}); "
        "expected approximately 0.00 +/- 0.10."
    )


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_end_to_end_pipeline_is_ephemeral_with_real_onnx(
    model_id: str,
    lfw_by_person: dict[str, list[Path | np.ndarray]],
    model_bundles: dict[str, tuple[object, object]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    detector, embedder = model_bundles[model_id]
    profile = load_calibration_profile(model_id, calibration_dir=DEFAULT_CALIBRATION_DIR)
    pipeline = FamilySimilarityPipeline(
        detector=detector,
        embedder=embedder,
        calibration=profile,
    )

    # Pick three distinct identities with detectable faces.
    selected_rgb: list[np.ndarray] = []
    for person in sorted(lfw_by_person):
        for item in lfw_by_person[person]:
            img_rgb = _load_item_rgb(item)
            if detector.detect(img_rgb):
                selected_rgb.append(img_rgb)
                break
        if len(selected_rgb) == 3:
            break
    assert len(selected_rgb) == 3

    monkeypatch.chdir(tmp_path)
    result = pipeline.compare(
        subject=PersonInput("subject_1", "Subject 1", [selected_rgb[0]]),
        relatives=[
            PersonInput("rel_a", "Relative A", [selected_rgb[1]]),
            PersonInput("rel_b", "Relative B", [selected_rgb[2]]),
        ],
    )

    assert result.model_id == model_id
    assert result.subject_id == "subject_1"
    assert result.subject_label == "Subject 1"
    assert len(result.scores) == 2
    assert sum(s.relative_share_pct for s in result.scores) == pytest.approx(100.0, abs=1e-6)
    assert all(0.0 < s.calibrated_likeness_pct < 100.0 for s in result.scores)
    assert list(tmp_path.rglob("*")) == []


def test_real_onnx_detector_handles_tight_zero_margin_crop(
    lfw_by_person: dict[str, list[Path | np.ndarray]],
    model_bundles: dict[str, tuple[object, object]],
) -> None:
    detector, _ = model_bundles["auraface_v1"]
    tight_found = 0
    checked = 0
    for person in sorted(lfw_by_person):
        img_rgb = _load_item_rgb(lfw_by_person[person][0])
        faces = detector.detect(img_rgb)
        if not faces:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in faces[0].bbox)
        crop = img_rgb[max(0, y1) : y2, max(0, x1) : x2]
        if crop.shape[0] < 40 or crop.shape[1] < 40:
            continue
        checked += 1
        if detector.detect(crop):
            tight_found += 1
        if checked >= 10:
            break
    assert checked >= 5
    assert tight_found == checked
