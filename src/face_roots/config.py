"""Configuration constants and pluggable model specifications."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_REPO_ROOT = Path(__file__).resolve().parents[2]
_IS_REPO_CHECKOUT = (_REPO_ROOT / "pyproject.toml").is_file()
DEFAULT_CACHE_DIR = (
    _REPO_ROOT / ".cache" / "models" if _IS_REPO_CHECKOUT else Path(".cache/models")
)
DEFAULT_CALIBRATION_DIR = (
    _REPO_ROOT / "calibration"
    if _IS_REPO_CHECKOUT and (_REPO_ROOT / "calibration").is_dir()
    else Path("calibration")
)
MIN_FACE_PX = 60.0
MAX_PHOTOS_PER_PERSON = 5
EMBEDDING_DIM = 512


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Metadata describing a pure-ONNX detector + embedder model pack."""

    model_id: str
    display_name: str
    license: str
    commercial_ok: bool
    source_type: Literal["huggingface", "github_zip"]
    source_id: str
    detector_filename: str
    embedder_filename: str
    input_channel_order: Literal["rgb", "bgr"] = "rgb"
    embedding_dim: int = EMBEDDING_DIM


MODEL_SPECS: dict[str, ModelSpec] = {
    "auraface_v1": ModelSpec(
        model_id="auraface_v1",
        display_name="AuraFace v1 (Apache-2.0)",
        license="Apache-2.0",
        commercial_ok=True,
        source_type="huggingface",
        source_id="fal/AuraFace-v1",
        detector_filename="scrfd_10g_bnkps.onnx",
        embedder_filename="glintr100.onnx",
        input_channel_order="rgb",
    ),
    "buffalo_l": ModelSpec(
        model_id="buffalo_l",
        display_name="InsightFace buffalo_l (Non-commercial research)",
        license="Non-commercial research only",
        commercial_ok=False,
        source_type="github_zip",
        source_id="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        detector_filename="det_10g.onnx",
        embedder_filename="w600k_r50.onnx",
        input_channel_order="rgb",
    ),
}

DEFAULT_MODEL_ID = "auraface_v1"
