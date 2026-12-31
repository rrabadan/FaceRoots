"""Calibration profile I/O and similarity scoring math."""

from familiar_faces.scoring.calibration import (
    calibration_path_for,
    default_calibration_profile,
    fit_unrelated_baseline,
    load_calibration_profile,
    save_calibration_profile,
)
from familiar_faces.scoring.metrics import (
    aggregate_embeddings,
    calibrated_likeness_pct,
    cosine_similarity,
    l2_normalize,
    relative_shares_pct,
    score_relatives,
    z_score,
)

__all__ = [
    "aggregate_embeddings",
    "calibrated_likeness_pct",
    "calibration_path_for",
    "cosine_similarity",
    "default_calibration_profile",
    "fit_unrelated_baseline",
    "l2_normalize",
    "load_calibration_profile",
    "relative_shares_pct",
    "save_calibration_profile",
    "score_relatives",
    "z_score",
]
