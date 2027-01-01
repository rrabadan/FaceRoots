"""Evaluate local family folders and optional KinFaceW-II pairs."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from face_roots.config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CALIBRATION_DIR,
    DEFAULT_MODEL_ID,
    MODEL_SPECS,
)
from face_roots.models.align import align_face_112
from face_roots.models.registry import create_detector, create_embedder
from face_roots.pipeline import FamilySimilarityPipeline
from face_roots.scoring.calibration import load_calibration_profile
from face_roots.scoring.metrics import cosine_similarity, l2_normalize
from face_roots.types import ComparisonResult, FaceDetector, FaceEmbedder, PersonInput

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
DEFAULT_SUBJECT_PREFIXES: tuple[str, ...] = ("subject", "child")

KINFACEW_RELATIONS: tuple[tuple[str, str, str], ...] = (
    ("F-D", "fd_pairs.mat", "father-dau"),
    ("F-S", "fs_pairs.mat", "father-son"),
    ("M-D", "md_pairs.mat", "mother-dau"),
    ("M-S", "ms_pairs.mat", "mother-son"),
)


@dataclass(frozen=True, slots=True)
class FamilyEvalSummary:
    """Evaluation output for a single local family directory."""

    family_name: str
    results: tuple[ComparisonResult, ...]


@dataclass(frozen=True, slots=True)
class KinFaceRelationResult:
    """Summary statistics for a single KinFaceW-II relationship subset."""

    relation: str
    num_pos: int
    num_neg: int
    num_skipped: int
    pos_mean: float
    pos_std: float
    neg_mean: float
    neg_std: float
    roc_auc: float | None


def load_image_rgb(path: Path) -> np.ndarray:
    """Decode an image file (applying EXIF rotation) into an (H, W, 3) uint8 RGB array."""
    with Image.open(path) as img:
        try:
            transposed = ImageOps.exif_transpose(img)
        except (OSError, ValueError, SyntaxError, KeyError, TypeError, AttributeError):
            transposed = img
        return np.ascontiguousarray(transposed.convert("RGB"), dtype=np.uint8)


def _list_image_files(folder: Path) -> list[Path]:
    """Return sorted image files inside folder matching IMAGE_EXTENSIONS."""
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_subject_prefixes(raw: Sequence[str] | None) -> tuple[str, ...]:
    """Parse repeatable or comma-separated --subject-prefix values."""
    if raw is None:
        return DEFAULT_SUBJECT_PREFIXES

    prefixes: list[str] = []
    seen: set[str] = set()
    for item in raw:
        for part in item.split(","):
            cleaned = part.strip().lower()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                prefixes.append(cleaned)

    if not prefixes:
        raise ValueError("At least one non-empty --subject-prefix is required")
    return tuple(prefixes)


def discover_families(
    families_dir: Path,
    subject_prefixes: Sequence[str] = DEFAULT_SUBJECT_PREFIXES,
) -> list[tuple[str, list[PersonInput], list[PersonInput]]]:
    """Discover (<family_name>, subjects, relatives) tuples under families_dir.

    Layout: <families_dir>/<family>/<person>/*.{jpg,jpeg,png,webp}
    Subdirectories whose lowercase name starts with any prefix in ``subject_prefixes``
    (default: ``'subject'`` or ``'child'``) are treated as subjects; all other
    subdirectories are treated as relatives.
    """
    if not families_dir.is_dir():
        raise FileNotFoundError(
            f"families_dir does not exist or is not a directory: {families_dir}"
        )

    prefixes = tuple(p.strip().lower() for p in subject_prefixes if p.strip())
    if not prefixes:
        raise ValueError("At least one non-empty subject prefix is required")

    families: list[tuple[str, list[PersonInput], list[PersonInput]]] = []
    for family_path in sorted(p for p in families_dir.iterdir() if p.is_dir()):
        subjects: list[PersonInput] = []
        relatives: list[PersonInput] = []

        for person_path in sorted(p for p in family_path.iterdir() if p.is_dir()):
            image_paths = _list_image_files(person_path)
            if not image_paths:
                continue
            images_rgb: list[np.ndarray] = []
            for p in image_paths:
                try:
                    images_rgb.append(load_image_rgb(p))
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    print(f"[warn] skipping unreadable image {p}: {exc}")
                    continue
            if not images_rgb:
                print(
                    f"[warn] {family_path.name}/{person_path.name}: no readable images (skipped)"
                )
                continue
            person_name = person_path.name
            person = PersonInput(
                person_id=f"{family_path.name}/{person_name}",
                label=person_name,
                images_rgb=images_rgb,
            )
            if person_name.lower().startswith(prefixes):
                subjects.append(person)
            else:
                relatives.append(person)

        families.append((family_path.name, subjects, relatives))

    return families


def evaluate_families(
    families_dir: Path,
    pipeline: FamilySimilarityPipeline,
    subject_prefixes: Sequence[str] = DEFAULT_SUBJECT_PREFIXES,
) -> list[FamilyEvalSummary]:
    """Run FamilySimilarityPipeline.compare_many on each valid local family folder."""
    summaries: list[FamilyEvalSummary] = []
    for family_name, subjects, relatives in discover_families(
        families_dir, subject_prefixes=subject_prefixes
    ):
        if not subjects or not relatives:
            print(
                f"[skip] {family_name}: found {len(subjects)} subject(s) and "
                f"{len(relatives)} relative(s) (need >=1 of each)"
            )
            continue
        try:
            results = pipeline.compare_many(subjects, relatives)
        except ValueError as exc:
            print(f"[skip] {family_name}: {exc}")
            continue
        summaries.append(FamilyEvalSummary(family_name=family_name, results=tuple(results)))
    return summaries


def format_family_summaries(summaries: list[FamilyEvalSummary]) -> str:
    """Format local family evaluation summaries as readable text."""
    if not summaries:
        return "No valid family folders were evaluated."

    lines: list[str] = []
    for summary in summaries:
        lines.append(f"=== Family: {summary.family_name} ===")
        for res in summary.results:
            if res.is_low_overall_match:
                verdict = "Low overall resemblance"
            elif res.is_balanced:
                verdict = "Balanced / Too close to call"
            else:
                verdict = f"Closest: {res.winner_label}"
            lines.append(f"  Subject: {res.subject_label} -> {verdict}")
            for score in res.scores:
                lines.append(
                    f"    - {score.label}: cos={score.raw_cosine:.4f}, "
                    f"z={score.z_score:+.2f}, likeness={score.calibrated_likeness_pct:.1f}%, "
                    f"split={score.relative_share_pct:.1f}%"
                )
            for warning in res.warnings:
                lines.append(f"    ! warning: {warning}")
    return "\n".join(lines)


def _unwrap_mat_str(value: object) -> str:
    """Unwrap a MATLAB cell/char entry from scipy.io.loadmat into a plain str."""
    arr = np.asarray(value)
    while arr.ndim > 0 and arr.size == 1 and arr.dtype == object:
        arr = np.asarray(arr.item())
    if arr.ndim == 0:
        return str(arr.item()).strip()
    return str(np.squeeze(arr)).strip()


def _unwrap_mat_int(value: object) -> int:
    """Unwrap a MATLAB numeric scalar entry from scipy.io.loadmat into an int."""
    arr = np.asarray(value)
    return int(np.squeeze(arr).item())


def load_kinfacew_pairs(
    kinfacew_dir: Path,
    mat_filename: str,
    image_subdir: str,
) -> list[tuple[int, Path, Path]]:
    """Load (label, img1_path, img2_path) pairs from a KinFaceW-II metadata .mat file."""
    from scipy.io import loadmat

    mat_path = kinfacew_dir / "meta_data" / mat_filename
    if not mat_path.is_file():
        raise FileNotFoundError(f"KinFaceW-II metadata file not found: {mat_path}")

    img_dir = kinfacew_dir / "images" / image_subdir
    if not img_dir.is_dir():
        raise FileNotFoundError(f"KinFaceW-II image directory not found: {img_dir}")

    mat = loadmat(str(mat_path))
    if "pairs" not in mat:
        raise KeyError(f"Expected 'pairs' key in {mat_path}, found: {sorted(mat.keys())}")

    raw_pairs = mat["pairs"]
    pairs: list[tuple[int, Path, Path]] = []
    for row in raw_pairs:
        label = _unwrap_mat_int(row[1])
        img1 = _unwrap_mat_str(row[2])
        img2 = _unwrap_mat_str(row[3])
        pairs.append((label, img_dir / img1, img_dir / img2))
    return pairs


def _embed_path_cached(
    path: Path,
    detector: FaceDetector,
    embedder: FaceEmbedder,
    cache: dict[Path, np.ndarray | None],
) -> np.ndarray | None:
    """Load an image file in RAM, detect largest face, align, embed, and cache."""
    if path in cache:
        return cache[path]
    if not path.is_file():
        cache[path] = None
        return None

    try:
        rgb = load_image_rgb(path)
        faces = detector.detect(rgb)
        if not faces:
            cache[path] = None
            return None

        selected = max(faces, key=lambda f: f.area)
        crop = align_face_112(rgb, selected.landmarks_5)
        embedding = l2_normalize(embedder.embed(crop))
    except (UnidentifiedImageError, OSError, ValueError):
        cache[path] = None
        return None
    cache[path] = embedding
    return embedding


def evaluate_kinfacew(
    kinfacew_dir: Path,
    detector: FaceDetector,
    embedder: FaceEmbedder,
) -> list[KinFaceRelationResult]:
    """Evaluate KinFaceW-II F-D, F-S, M-D, M-S subsets for ROC-AUC and same-sex skew."""
    from sklearn.metrics import roc_auc_score

    results: list[KinFaceRelationResult] = []
    cache: dict[Path, np.ndarray | None] = {}

    for relation, mat_filename, image_subdir in KINFACEW_RELATIONS:
        pairs = load_kinfacew_pairs(kinfacew_dir, mat_filename, image_subdir)
        labels: list[int] = []
        scores: list[float] = []
        pos_scores: list[float] = []
        neg_scores: list[float] = []
        skipped = 0

        for label, img1_path, img2_path in pairs:
            emb1 = _embed_path_cached(img1_path, detector, embedder, cache)
            if emb1 is None:
                skipped += 1
                continue
            emb2 = _embed_path_cached(img2_path, detector, embedder, cache)
            if emb2 is None:
                skipped += 1
                continue
            cos = cosine_similarity(emb1, emb2)
            labels.append(1 if label == 1 else 0)
            scores.append(cos)
            if label == 1:
                pos_scores.append(cos)
            else:
                neg_scores.append(cos)

        pos_arr = np.asarray(pos_scores, dtype=np.float64)
        neg_arr = np.asarray(neg_scores, dtype=np.float64)
        auc: float | None = None
        if pos_arr.size > 0 and neg_arr.size > 0:
            auc = float(roc_auc_score(labels, scores))

        results.append(
            KinFaceRelationResult(
                relation=relation,
                num_pos=int(pos_arr.size),
                num_neg=int(neg_arr.size),
                num_skipped=skipped,
                pos_mean=float(np.mean(pos_arr)) if pos_arr.size > 0 else float("nan"),
                pos_std=float(np.std(pos_arr, ddof=0)) if pos_arr.size > 0 else float("nan"),
                neg_mean=float(np.mean(neg_arr)) if neg_arr.size > 0 else float("nan"),
                neg_std=float(np.std(neg_arr, ddof=0)) if neg_arr.size > 0 else float("nan"),
                roc_auc=auc,
            )
        )

    return results


def format_kinfacew_results(results: list[KinFaceRelationResult]) -> str:
    """Format KinFaceW-II evaluation metrics with same-sex skew comparison."""
    lines = ["=== KinFaceW-II Evaluation ==="]
    by_rel = {r.relation: r for r in results}
    for res in results:
        auc_str = f"{res.roc_auc:.4f}" if res.roc_auc is not None else "n/a"
        lines.append(
            f"  {res.relation}: AUC={auc_str} | "
            f"pos={res.pos_mean:.4f}±{res.pos_std:.4f} (n={res.num_pos}) | "
            f"neg={res.neg_mean:.4f}±{res.neg_std:.4f} (n={res.num_neg}) | "
            f"skipped={res.num_skipped}"
        )

    if {"F-S", "F-D"}.issubset(by_rel):
        fs, fd = by_rel["F-S"], by_rel["F-D"]
        if np.isfinite(fs.pos_mean) and np.isfinite(fd.pos_mean):
            lines.append(f"  Same-sex skew (F-S - F-D pos mean): {fs.pos_mean - fd.pos_mean:+.4f}")
    if {"M-D", "M-S"}.issubset(by_rel):
        md, ms = by_rel["M-D"], by_rel["M-S"]
        if np.isfinite(md.pos_mean) and np.isfinite(ms.pos_mean):
            lines.append(f"  Same-sex skew (M-D - M-S pos mean): {md.pos_mean - ms.pos_mean:+.4f}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate calibrated similarity on local family folders or KinFaceW-II."
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_SPECS.keys()),
        default=DEFAULT_MODEL_ID,
        help="Model backbone to evaluate.",
    )
    parser.add_argument(
        "--families-dir",
        type=Path,
        default=None,
        help="Optional local folder of family subdirectories.",
    )
    parser.add_argument(
        "--subject-prefix",
        action="append",
        default=None,
        help=(
            "Case-insensitive subfolder prefix(es) identifying subjects in --families-dir "
            "(matches any folder name starting with a prefix; repeatable or comma-separated; "
            "defaults to 'subject,child')."
        ),
    )
    parser.add_argument(
        "--kinfacew-dir",
        type=Path,
        default=None,
        help="Optional local KinFaceW-II directory (F-S/F-D/M-S/M-D breakdown).",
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
        help="Directory containing calibration JSON profiles.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.families_dir is None and args.kinfacew_dir is None:
        print(
            "Nothing to evaluate: pass --families-dir and/or --kinfacew-dir.\n\n"
            "Local families layout:\n"
            "  <families_dir>/<family>/<person>/*.{jpg,jpeg,png,webp}\n"
            "  (subfolders starting with 'subject' or 'child' by default are subjects;\n"
            "   override with --subject-prefix; all others are relatives)\n\n"
            "KinFaceW-II layout:\n"
            "  <kinfacew_dir>/meta_data/{fd,fs,md,ms}_pairs.mat\n"
            "  <kinfacew_dir>/images/{father-dau,father-son,mother-dau,mother-son}/\n"
        )
        return

    try:
        subject_prefixes = parse_subject_prefixes(args.subject_prefix)
    except ValueError as exc:
        parser.error(str(exc))

    detector = create_detector(args.model, cache_dir=args.cache_dir)
    embedder = create_embedder(args.model, cache_dir=args.cache_dir)
    profile = load_calibration_profile(args.model, calibration_dir=args.calibration_dir)
    print(
        f"Model: {args.model} | Calibration: mu={profile.mu_unrel:.4f}, "
        f"sigma={profile.sigma_unrel:.4f}, num_pairs={profile.num_pairs}"
    )

    if args.families_dir is not None:
        pipeline = FamilySimilarityPipeline(
            detector=detector,
            embedder=embedder,
            calibration=profile,
        )
        summaries = evaluate_families(
            args.families_dir,
            pipeline,
            subject_prefixes=subject_prefixes,
        )
        print(format_family_summaries(summaries))

    if args.kinfacew_dir is not None:
        kin_results = evaluate_kinfacew(args.kinfacew_dir, detector, embedder)
        print(format_kinfacew_results(kin_results))


if __name__ == "__main__":
    main()
