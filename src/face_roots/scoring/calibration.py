"""Empirical calibration profile loading, saving, and unrelated-baseline fitting."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

from face_roots.config import DEFAULT_CALIBRATION_DIR
from face_roots.types import CalibrationProfile

MIN_SIGMA_UNREL = 1e-4


def _validate_finite_profile(profile: CalibrationProfile) -> CalibrationProfile:
    """Ensure all floating-point parameters on a CalibrationProfile are finite."""
    numeric_fields = (
        "mu_unrel",
        "sigma_unrel",
        "logistic_midpoint_z",
        "logistic_slope",
        "softmax_temperature",
        "balanced_delta_z",
        "low_match_min_z",
    )
    for field_name in numeric_fields:
        value = float(getattr(profile, field_name))
        if not math.isfinite(value):
            raise ValueError(f"CalibrationProfile.{field_name} must be finite, got {value}")
    return profile


def default_calibration_profile(model_id: str) -> CalibrationProfile:
    """Return a conservative fallback calibration profile before LFW fitting."""
    return CalibrationProfile(model_id=model_id)


def calibration_path_for(
    model_id: str,
    calibration_dir: Path = DEFAULT_CALIBRATION_DIR,
) -> Path:
    """Return the canonical JSON path for a model's calibration profile."""
    return Path(calibration_dir) / f"{model_id}.json"


def load_calibration_profile(
    model_id: str,
    calibration_dir: Path = DEFAULT_CALIBRATION_DIR,
) -> CalibrationProfile:
    """Load calibration profile JSON if present, otherwise return the fallback default."""
    path = calibration_path_for(model_id, calibration_dir=calibration_dir)
    if not path.exists():
        warnings.warn(
            f"Calibration profile not found at {path}; falling back to generic defaults "
            f"for '{model_id}'.",
            UserWarning,
            stacklevel=2,
        )
        return default_calibration_profile(model_id)
    profile = CalibrationProfile.model_validate_json(path.read_text(encoding="utf-8"))
    if profile.model_id != model_id:
        raise ValueError(
            f"Calibration profile model_id mismatch in {path}: "
            f"expected '{model_id}', got '{profile.model_id}'"
        )
    return _validate_finite_profile(profile)


def save_calibration_profile(
    profile: CalibrationProfile,
    calibration_dir: Path = DEFAULT_CALIBRATION_DIR,
) -> Path:
    """Persist a calibration profile as formatted JSON and return its path."""
    _validate_finite_profile(profile)
    path = calibration_path_for(profile.model_id, calibration_dir=calibration_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def fit_unrelated_baseline(
    model_id: str,
    unrelated_cosines: np.ndarray,
    base_profile: CalibrationProfile | None = None,
) -> CalibrationProfile:
    """Estimate (mu_unrel, sigma_unrel) from unrelated-pair cosine similarities."""
    values = np.asarray(unrelated_cosines, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("unrelated_cosines must be non-empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("unrelated_cosines must contain only finite values")

    mu = float(np.mean(values))
    sigma = float(max(np.std(values, ddof=0), MIN_SIGMA_UNREL))
    if not (math.isfinite(mu) and math.isfinite(sigma)):
        raise ValueError(f"Fitted baseline is non-finite: mu={mu}, sigma={sigma}")

    base = base_profile if base_profile is not None else default_calibration_profile(model_id)
    fitted = base.model_copy(
        update={
            "model_id": model_id,
            "mu_unrel": mu,
            "sigma_unrel": sigma,
            "num_pairs": int(values.size),
        }
    )
    return _validate_finite_profile(fitted)
