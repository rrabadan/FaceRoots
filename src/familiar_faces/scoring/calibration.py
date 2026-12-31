"""Empirical calibration profile loading, saving, and unrelated-baseline fitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from familiar_faces.config import DEFAULT_CALIBRATION_DIR
from familiar_faces.types import CalibrationProfile

MIN_SIGMA_UNREL = 1e-4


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
        return default_calibration_profile(model_id)
    return CalibrationProfile.model_validate_json(path.read_text(encoding="utf-8"))


def save_calibration_profile(
    profile: CalibrationProfile,
    calibration_dir: Path = DEFAULT_CALIBRATION_DIR,
) -> Path:
    """Persist a calibration profile as formatted JSON and return its path."""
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

    mu = float(np.mean(values))
    sigma = float(max(np.std(values, ddof=0), MIN_SIGMA_UNREL))
    base = base_profile if base_profile is not None else default_calibration_profile(model_id)
    return base.model_copy(
        update={
            "model_id": model_id,
            "mu_unrel": mu,
            "sigma_unrel": sigma,
            "num_pairs": int(values.size),
        }
    )
