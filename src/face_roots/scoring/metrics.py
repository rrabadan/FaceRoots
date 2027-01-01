"""Pure-NumPy embedding aggregation, calibration, and relative similarity scoring."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from face_roots.scoring.calibration import MIN_SIGMA_UNREL
from face_roots.types import (
    CalibrationProfile,
    ComparisonResult,
    PersonEmbedding,
    RelativeScore,
)

_MAX_ABS_LOGIT = 700.0
_MIN_LIKENESS_PCT = 1e-12


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 copy of vec."""
    arr = np.asarray(vec, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot L2-normalize an empty vector")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cannot L2-normalize vector containing non-finite values")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError(f"Cannot L2-normalize vector with invalid norm: {norm}")
    result = (arr / norm).astype(np.float32)
    if not np.all(np.isfinite(result)):
        raise ValueError("L2-normalization produced non-finite values")
    return result


def aggregate_embeddings(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    """Compute an unweighted L2-normalized mean embedding across 1+ face embeddings."""
    if not embeddings:
        raise ValueError("Cannot aggregate an empty sequence of embeddings")
    normalized = [l2_normalize(e).astype(np.float64) for e in embeddings]
    mean_vec = np.mean(np.stack(normalized, axis=0), axis=0)
    return l2_normalize(mean_vec)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two embeddings in [-1, 1]."""
    va = l2_normalize(a).astype(np.float64)
    vb = l2_normalize(b).astype(np.float64)
    if va.shape != vb.shape:
        raise ValueError(f"Embedding shapes must match, got {va.shape} and {vb.shape}")
    dot = float(np.dot(va, vb))
    if not math.isfinite(dot):
        raise ValueError(f"Cosine similarity is non-finite: {dot}")
    return float(np.clip(dot, -1.0, 1.0))


def mean_pairwise_cosine(
    embeddings_a: Sequence[np.ndarray],
    embeddings_b: Sequence[np.ndarray],
) -> float:
    """Compute the unweighted mean cosine similarity across all pairs (a_i, b_j).

    Unlike cosine(mean(a), mean(b)), the expected value does not grow with the
    number of photos per person, keeping multi-photo scores comparable to a
    single-photo unrelated baseline.
    """
    if not embeddings_a:
        raise ValueError("embeddings_a must be non-empty")
    if not embeddings_b:
        raise ValueError("embeddings_b must be non-empty")

    norm_a = [l2_normalize(e).astype(np.float64) for e in embeddings_a]
    norm_b = [l2_normalize(e).astype(np.float64) for e in embeddings_b]
    expected_shape = norm_a[0].shape
    for vec in (*norm_a, *norm_b):
        if vec.shape != expected_shape:
            raise ValueError(f"Embedding shapes must match, got {expected_shape} and {vec.shape}")

    mat_a = np.stack(norm_a, axis=0)
    mat_b = np.stack(norm_b, axis=0)
    mean_cos = float(np.mean(mat_a @ mat_b.T))
    if not math.isfinite(mean_cos):
        raise ValueError(f"Mean pairwise cosine similarity is non-finite: {mean_cos}")
    return float(np.clip(mean_cos, -1.0, 1.0))


def z_score(raw_cosine: float, profile: CalibrationProfile) -> float:
    """Standardize raw cosine similarity against the unrelated-pair baseline."""
    raw = float(raw_cosine)
    mu = float(profile.mu_unrel)
    sigma = float(profile.sigma_unrel)
    if not (math.isfinite(raw) and math.isfinite(mu) and math.isfinite(sigma)):
        raise ValueError(f"Non-finite z-score input: raw={raw}, mu={mu}, sigma={sigma}")
    safe_sigma = max(sigma, MIN_SIGMA_UNREL)
    z = (raw - mu) / safe_sigma
    if not math.isfinite(z):
        raise ValueError(f"Computed z-score is non-finite: {z}")
    return z


def calibrated_likeness_pct(z: float, profile: CalibrationProfile) -> float:
    """Map a z-score monotonically into a (0, 100) calibrated likeness percentage."""
    zf = float(z)
    slope = float(profile.logistic_slope)
    midpoint = float(profile.logistic_midpoint_z)
    if not (math.isfinite(zf) and math.isfinite(slope) and math.isfinite(midpoint)):
        raise ValueError(
            f"Non-finite logistic input: z={zf}, slope={slope}, midpoint={midpoint}"
        )

    logit = slope * (zf - midpoint)
    clamped_logit = max(-_MAX_ABS_LOGIT, min(_MAX_ABS_LOGIT, logit))
    # Numerically stable sigmoid.
    if clamped_logit >= 0.0:
        prob = 1.0 / (1.0 + math.exp(-clamped_logit))
    else:
        exp_logit = math.exp(clamped_logit)
        prob = exp_logit / (1.0 + exp_logit)

    pct = 100.0 * prob
    return float(min(max(pct, _MIN_LIKENESS_PCT), 100.0 - _MIN_LIKENESS_PCT))


def relative_shares_pct(z_scores: Sequence[float], temperature: float) -> list[float]:
    """Compute temperature-scaled softmax percentage splits summing to 100.0."""
    if not z_scores:
        raise ValueError("z_scores must be non-empty")
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")

    arr = np.asarray(z_scores, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("z_scores must contain only finite values")

    # Subtract max BEFORE dividing by temperature so extreme z/temp never causes inf - inf.
    shifted = (arr - np.max(arr)) / temp
    exp_vals = np.exp(shifted)
    total = float(np.sum(exp_vals))
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError(f"Softmax normalization produced invalid denominator: {total}")
    probs = exp_vals / total
    return [float(100.0 * p) for p in probs]


def score_relatives(
    subject: PersonEmbedding,
    relatives: Sequence[PersonEmbedding],
    profile: CalibrationProfile,
) -> ComparisonResult:
    """Score a subject embedding against one or more relative embeddings."""
    if not relatives:
        raise ValueError("At least one relative is required for comparison")

    subject_vecs = subject.photo_embeddings if subject.photo_embeddings else (subject.embedding,)
    raw_cosines = [
        mean_pairwise_cosine(
            subject_vecs,
            rel.photo_embeddings if rel.photo_embeddings else (rel.embedding,),
        )
        for rel in relatives
    ]
    z_scores = [z_score(c, profile) for c in raw_cosines]
    likenesses = [calibrated_likeness_pct(z, profile) for z in z_scores]
    shares = relative_shares_pct(z_scores, temperature=profile.softmax_temperature)

    scores = tuple(
        RelativeScore(
            relative_id=rel.person_id,
            label=rel.label,
            raw_cosine=cos,
            z_score=z,
            calibrated_likeness_pct=like,
            relative_share_pct=share,
        )
        for rel, cos, z, like, share in zip(
            relatives, raw_cosines, z_scores, likenesses, shares, strict=True
        )
    )

    ranked = sorted(scores, key=lambda s: s.z_score, reverse=True)
    max_z = ranked[0].z_score
    is_low_overall_match = max_z < profile.low_match_min_z
    is_balanced = (
        len(ranked) >= 2 and (ranked[0].z_score - ranked[1].z_score) < profile.balanced_delta_z
    )
    winner_label = None if (is_balanced or is_low_overall_match) else ranked[0].label

    warnings: list[str] = list(subject.warnings)
    for rel in relatives:
        warnings.extend(rel.warnings)

    return ComparisonResult(
        model_id=profile.model_id,
        subject_id=subject.person_id,
        subject_label=subject.label,
        scores=scores,
        winner_label=winner_label,
        is_balanced=is_balanced,
        is_low_overall_match=is_low_overall_match,
        warnings=tuple(warnings),
        subject_embedding=subject,
        relative_embeddings=tuple(relatives),
    )
