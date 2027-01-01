"""Estimate LFW unrelated-pair calibration baseline and same-person sanity stats."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from face_roots.config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CALIBRATION_DIR,
    DEFAULT_MODEL_ID,
    MODEL_SPECS,
)
from face_roots.models.align import align_face_112
from face_roots.models.registry import create_detector, create_embedder
from face_roots.scoring.calibration import (
    calibration_path_for,
    fit_unrelated_baseline,
    load_calibration_profile,
    save_calibration_profile,
)
from face_roots.scoring.metrics import cosine_similarity, l2_normalize
from face_roots.types import CalibrationProfile, FaceDetector, FaceEmbedder

DEFAULT_LFW_DATA_HOME = Path(".cache/lfw")
MIN_SAME_PERSON_MEAN_COSINE = 0.50


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Summary metrics produced by LFW calibration and sanity verification."""

    profile: CalibrationProfile
    unrelated_cosines: np.ndarray
    same_cosines: np.ndarray
    num_images_embedded: int
    num_images_skipped: int
    same_mean: float
    same_std: float
    rgb_sanity_ok: bool


def to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    """Convert an image array (float [0, 1], float [0, 255], or uint8) to uint8 RGB."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {arr.shape}")

    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)

    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("Image contains non-finite floating-point values")
        max_val = float(np.max(arr)) if arr.size else 0.0
        min_val = float(np.min(arr)) if arr.size else 0.0
        if max_val <= 1.0 + 1e-6 and min_val >= -1e-6:
            scaled = np.rint(np.clip(arr, 0.0, 1.0) * 255.0)
        else:
            scaled = np.rint(np.clip(arr, 0.0, 255.0))
        return np.ascontiguousarray(scaled, dtype=np.uint8)

    if np.issubdtype(arr.dtype, np.integer):
        return np.ascontiguousarray(np.clip(arr, 0, 255), dtype=np.uint8)

    raise ValueError(f"Unsupported image dtype: {arr.dtype}")


def load_lfw_dataset(data_home: Path = DEFAULT_LFW_DATA_HOME) -> tuple[np.ndarray, np.ndarray]:
    """Load full 250x250 LFW people dataset (min_faces_per_person=2, color RGB, resize=1.0)."""
    from sklearn.datasets import fetch_lfw_people

    data_home.mkdir(parents=True, exist_ok=True)
    # slice_=None preserves full 250x250 portraits; sklearn's default tight crop breaks SCRFD.
    lfw = fetch_lfw_people(
        data_home=str(data_home),
        min_faces_per_person=2,
        color=True,
        resize=1.0,
        slice_=None,
    )
    return lfw.images, lfw.target


def _embed_image_cached(
    index: int,
    images: Sequence[np.ndarray] | np.ndarray,
    detector: FaceDetector,
    embedder: FaceEmbedder,
    cache: dict[int, np.ndarray | None],
) -> np.ndarray | None:
    """Detect largest face, align to 112x112, embed, and cache in RAM."""
    if index in cache:
        return cache[index]

    rgb = to_uint8_rgb(images[index])
    faces = detector.detect(rgb)
    if not faces:
        cache[index] = None
        return None

    selected = max(faces, key=lambda f: f.area)
    try:
        crop = align_face_112(rgb, selected.landmarks_5)
        embedding = l2_normalize(embedder.embed(crop))
    except ValueError:
        cache[index] = None
        return None
    cache[index] = embedding
    return embedding


def _sample_unrelated_cosines(
    images: Sequence[np.ndarray] | np.ndarray,
    labels: np.ndarray,
    detector: FaceDetector,
    embedder: FaceEmbedder,
    cache: dict[int, np.ndarray | None],
    num_pairs: int,
    rng: np.random.Generator,
) -> list[float]:
    """Sample deterministic unique unrelated pairs, skipping images with zero faces."""
    unique_labels = np.unique(labels)
    if unique_labels.size < 2:
        raise ValueError("Need at least two distinct identities to sample unrelated pairs")

    n_images = len(labels)
    cosines: list[float] = []
    seen_pairs: set[tuple[int, int]] = set()
    max_attempts = max(num_pairs * 25, n_images * 4)

    for _ in range(max_attempts):
        if len(cosines) >= num_pairs:
            break
        i = int(rng.integers(0, n_images))
        j = int(rng.integers(0, n_images))
        if i == j or int(labels[i]) == int(labels[j]):
            continue
        pair = (i, j) if i < j else (j, i)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        emb_i = _embed_image_cached(pair[0], images, detector, embedder, cache)
        if emb_i is None:
            continue
        emb_j = _embed_image_cached(pair[1], images, detector, embedder, cache)
        if emb_j is None:
            continue
        cosines.append(cosine_similarity(emb_i, emb_j))

    return cosines


def _sample_same_person_cosines(
    images: Sequence[np.ndarray] | np.ndarray,
    labels: np.ndarray,
    detector: FaceDetector,
    embedder: FaceEmbedder,
    cache: dict[int, np.ndarray | None],
    num_pairs: int,
    rng: np.random.Generator,
) -> list[float]:
    """Sample deterministic unique same-person pairs balanced across identities."""
    if num_pairs <= 0:
        return []

    by_person: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        by_person[int(label)].append(idx)

    eligible = [idxs for idxs in by_person.values() if len(idxs) >= 2]
    if not eligible:
        return []

    max_possible = sum(len(idxs) * (len(idxs) - 1) // 2 for idxs in eligible)
    target = min(num_pairs, max_possible)
    cosines: list[float] = []
    seen_pairs: set[tuple[int, int]] = set()
    max_attempts = max(target * 25, len(eligible) * 5)

    for _ in range(max_attempts):
        if len(cosines) >= target:
            break
        person_idxs = eligible[int(rng.integers(0, len(eligible)))]
        a_pos, b_pos = rng.choice(len(person_idxs), size=2, replace=False)
        i = person_idxs[int(a_pos)]
        j = person_idxs[int(b_pos)]
        pair = (i, j) if i < j else (j, i)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        emb_i = _embed_image_cached(pair[0], images, detector, embedder, cache)
        if emb_i is None:
            continue
        emb_j = _embed_image_cached(pair[1], images, detector, embedder, cache)
        if emb_j is None:
            continue
        cosines.append(cosine_similarity(emb_i, emb_j))

    return cosines


def calibrate_from_dataset(
    model_id: str,
    images: Sequence[np.ndarray] | np.ndarray,
    targets: Sequence[int] | np.ndarray,
    detector: FaceDetector,
    embedder: FaceEmbedder,
    num_pairs: int = 1000,
    same_pairs: int = 200,
    seed: int = 42,
    base_profile: CalibrationProfile | None = None,
) -> CalibrationReport:
    """Compute unrelated-pair baseline and same-person sanity stats from labeled images."""
    if num_pairs < 1:
        raise ValueError(f"num_pairs must be >= 1, got {num_pairs}")
    if same_pairs < 0:
        raise ValueError(f"same_pairs must be >= 0, got {same_pairs}")

    labels = np.asarray(targets)
    if len(images) != len(labels):
        raise ValueError(
            f"images and targets length mismatch: {len(images)} != {len(labels)}"
        )

    rng = np.random.default_rng(seed)
    cache: dict[int, np.ndarray | None] = {}

    unrelated_list = _sample_unrelated_cosines(
        images=images,
        labels=labels,
        detector=detector,
        embedder=embedder,
        cache=cache,
        num_pairs=num_pairs,
        rng=rng,
    )
    if not unrelated_list:
        raise RuntimeError("No valid unrelated face pairs could be sampled (all images 0-face?)")
    if len(unrelated_list) < num_pairs:
        raise RuntimeError(
            f"Insufficient unrelated face pairs sampled: got {len(unrelated_list)} "
            f"of requested {num_pairs}"
        )

    same_list = _sample_same_person_cosines(
        images=images,
        labels=labels,
        detector=detector,
        embedder=embedder,
        cache=cache,
        num_pairs=same_pairs,
        rng=rng,
    )

    unrelated_arr = np.asarray(unrelated_list, dtype=np.float64)
    same_arr = np.asarray(same_list, dtype=np.float64)
    profile = fit_unrelated_baseline(model_id, unrelated_arr, base_profile=base_profile)

    if same_arr.size > 0:
        same_mean = float(np.mean(same_arr))
        same_std = float(np.std(same_arr, ddof=0))
        rgb_sanity_ok = same_mean > MIN_SAME_PERSON_MEAN_COSINE
    else:
        same_mean = float("nan")
        same_std = float("nan")
        rgb_sanity_ok = same_pairs == 0

    num_skipped = sum(1 for emb in cache.values() if emb is None)
    num_embedded = len(cache) - num_skipped

    return CalibrationReport(
        profile=profile,
        unrelated_cosines=unrelated_arr,
        same_cosines=same_arr,
        num_images_embedded=num_embedded,
        num_images_skipped=num_skipped,
        same_mean=same_mean,
        same_std=same_std,
        rgb_sanity_ok=rgb_sanity_ok,
    )


def format_report(report: CalibrationReport, output_path: Path | None) -> str:
    """Format a human-readable calibration summary with RGB/BGR sanity check."""
    saved_line = (
        f"Saved profile: {output_path}"
        if output_path is not None
        else "Saved profile: NOT SAVED (calibration sanity check failed)"
    )
    lines = [
        f"Model: {report.profile.model_id}",
        saved_line,
        (
            f"Images embedded: {report.num_images_embedded} "
            f"(skipped 0-face: {report.num_images_skipped})"
        ),
        (
            f"Unrelated pairs (n={report.profile.num_pairs}): "
            f"mean={report.profile.mu_unrel:.4f}, std={report.profile.sigma_unrel:.4f}"
        ),
    ]
    if report.same_cosines.size > 0:
        lines.append(
            f"Same-person pairs (n={report.same_cosines.size}): "
            f"mean={report.same_mean:.4f}, std={report.same_std:.4f}"
        )
        gap = report.same_mean - report.profile.mu_unrel
        lines.append(f"Mean cosine separation (same - unrelated): {gap:.4f}")
        if report.rgb_sanity_ok:
            lines.append(
                f"RGB/BGR sanity check: PASS (same-person mean > {MIN_SAME_PERSON_MEAN_COSINE:.2f})"
            )
        else:
            lines.append(
                f"WARNING: RGB/BGR sanity check FAILED "
                f"(same-person mean {report.same_mean:.4f} <= {MIN_SAME_PERSON_MEAN_COSINE:.2f}). "
                "Check image channel order (RGB vs BGR), normalization, and landmark alignment."
            )
    else:
        if report.rgb_sanity_ok:
            lines.append("Same-person pairs: skipped (0 requested)")
        else:
            lines.append(
                "WARNING: RGB/BGR sanity check FAILED (0 same-person pairs sampled)."
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute LFW unrelated-pair calibration baseline JSON."
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_SPECS.keys()),
        default=DEFAULT_MODEL_ID,
        help="Model backbone to calibrate.",
    )
    parser.add_argument(
        "--num-pairs",
        type=int,
        default=1000,
        help="Number of unrelated pairs to sample from LFW.",
    )
    parser.add_argument(
        "--same-pairs",
        type=int,
        default=200,
        help="Number of same-person pairs to sample for sanity checking.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic pair sampling.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory containing cached ONNX weights.",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=DEFAULT_CALIBRATION_DIR,
        help="Directory to write <model_id>.json calibration profile.",
    )
    parser.add_argument(
        "--data-home",
        type=Path,
        default=DEFAULT_LFW_DATA_HOME,
        help="Directory to cache downloaded LFW dataset files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.num_pairs < 1:
        raise SystemExit("--num-pairs must be >= 1")
    if args.same_pairs < 0:
        raise SystemExit("--same-pairs must be >= 0")

    print(f"Loading LFW dataset from {args.data_home}...")
    images, targets = load_lfw_dataset(data_home=args.data_home)
    print(f"Loaded {len(images)} LFW images across {len(np.unique(targets))} identities.")

    print(f"Loading detector and embedder for '{args.model}' from {args.cache_dir}...")
    detector = create_detector(args.model, cache_dir=args.cache_dir)
    embedder = create_embedder(args.model, cache_dir=args.cache_dir)

    existing_path = calibration_path_for(args.model, calibration_dir=args.calibration_dir)
    base_profile: CalibrationProfile | None = None
    if existing_path.exists():
        try:
            base_profile = load_calibration_profile(
                args.model, calibration_dir=args.calibration_dir
            )
        except (ValueError, OSError) as exc:
            print(
                f"Error loading existing calibration profile {existing_path}: {exc}",
                file=sys.stderr,
            )
            return 1

    report = calibrate_from_dataset(
        model_id=args.model,
        images=images,
        targets=targets,
        detector=detector,
        embedder=embedder,
        num_pairs=args.num_pairs,
        same_pairs=args.same_pairs,
        seed=args.seed,
        base_profile=base_profile,
    )
    if not report.rgb_sanity_ok:
        print(format_report(report, output_path=None))
        return 1

    output_path = save_calibration_profile(report.profile, calibration_dir=args.calibration_dir)
    print(format_report(report, output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
