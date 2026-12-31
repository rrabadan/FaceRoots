"""Pure-NumPy embedding aggregation, calibration, and relative similarity scoring."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from familiar_faces.types import (
    CalibrationProfile,
    ComparisonResult,
    PersonEmbedding,
    RelativeScore,
)


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 copy of vec."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0 or not math.isfinite(norm):
        raise ValueError(f"Cannot L2-normalize vector with invalid norm: {norm}")
    return arr / norm


def aggregate_embeddings(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    """Compute an unweighted L2-normalized mean embedding across 1+ face embeddings."""
    if not embeddings:
        raise ValueError("Cannot aggregate an empty sequence of embeddings")
    normalized = [l2_normalize(e) for e in embeddings]
    mean_vec = np.mean(np.stack(normalized, axis=0), axis=0)
    return l2_normalize(mean_vec)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two embeddings in [-1, 1]."""
    va = l2_normalize(a)
    vb = l2_normalize(b)
    return float(np.clip(np.dot(va, vb), -1.0, 1.0))


def z_score(raw_cosine: float, profile: CalibrationProfile) -> float:
    """Standardize raw cosine similarity against the unrelated-pair baseline."""
    return (raw_cosine - profile.mu_unrel) / profile.sigma_unrel


def calibrated_likeness_pct(z: float, profile: CalibrationProfile) -> float:
    """Map a z-score monotonically into a (0, 100) calibrated likeness percentage."""
    logit = profile.logistic_slope * (z - profile.logistic_midpoint_z)
    # Numerically stable sigmoid.
    if logit >= 0.0:
        prob = 1.0 / (1.0 + math.exp(-logit))
    else:
        exp_logit = math.exp(logit)
        prob = exp_logit / (1.0 + exp_logit)
    return 100.0 * prob


def relative_shares_pct(z_scores: Sequence[float], temperature: float) -> list[float]:
    """Compute temperature-scaled softmax percentage splits summing to 100.0."""
    if not z_scores:
        raise ValueError("z_scores must be non-empty")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    scaled = np.asarray(z_scores, dtype=np.float64) / temperature
    shifted = scaled - np.max(scaled)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals)
    return [float(100.0 * p) for p in probs]


def score_relatives(
    child: PersonEmbedding,
    relatives: Sequence[PersonEmbedding],
    profile: CalibrationProfile,
) -> ComparisonResult:
    """Score a child embedding against one or more relative embeddings."""
    if not relatives:
        raise ValueError("At least one relative is required for comparison")

    raw_cosines = [cosine_similarity(child.embedding, rel.embedding) for rel in relatives]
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

    warnings: list[str] = list(child.warnings)
    for rel in relatives:
        warnings.extend(rel.warnings)

    return ComparisonResult(
        model_id=profile.model_id,
        child_id=child.person_id,
        child_label=child.label,
        scores=scores,
        winner_label=winner_label,
        is_balanced=is_balanced,
        is_low_overall_match=is_low_overall_match,
        warnings=tuple(warnings),
        child_embedding=child,
        relative_embeddings=tuple(relatives),
    )
