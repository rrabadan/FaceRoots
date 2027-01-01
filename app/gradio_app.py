"""Interactive Gradio PoC UI for FaceRoots (ephemeral in-memory processing)."""

from __future__ import annotations

import atexit
import base64
import html
import io
import logging
import os
import shutil
import signal
import tempfile
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

# ZeroGPU requires `spaces` to be imported before `gradio`.
if os.environ.get("SPACES_ZERO_GPU") == "1":
    try:
        import spaces as _spaces  # noqa: F401
    except ImportError:
        logging.getLogger(__name__).warning(
            "SPACES_ZERO_GPU=1 is set but 'spaces' could not be imported."
        )

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402

from face_roots.config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CALIBRATION_DIR,
    DEFAULT_MODEL_ID,
    MAX_PHOTOS_PER_PERSON,
    MODEL_SPECS,
)
from face_roots.pipeline import FamilySimilarityPipeline
from face_roots.types import (
    CalibrationProfile,
    ComparisonResult,
    PersonEmbedding,
    PersonInput,
)

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_TOTAL_PIXELS_PER_RUN = 100_000_000

logger = logging.getLogger(__name__)

_MANAGED_TEMP_DIR: Path | None = None
_MANAGED_TEMP_LOCK = threading.Lock()
_DEFAULT_FACTORY: PipelineFactory | None = None
_DEFAULT_FACTORY_LOCK = threading.Lock()
_GRADIO_DELETE_CACHE: tuple[int, int] = (60, 60)


def _maybe_zero_gpu_decorator(duration: int = 60) -> Callable[[Callable[..., Any]], Any]:
    """Return ``spaces.GPU(duration=...)`` on HF ZeroGPU Spaces, else identity."""
    if os.environ.get("SPACES_ZERO_GPU") == "1":
        try:
            import spaces

            return spaces.GPU(duration=duration)
        except ImportError:
            logger.warning(
                "SPACES_ZERO_GPU=1 is set but the 'spaces' package is not installed; "
                "running without @spaces.GPU."
            )
    return lambda fn: fn


def _get_default_pipeline_factory() -> PipelineFactory:
    """Lazily initialize and cache the process-wide default pipeline factory."""
    global _DEFAULT_FACTORY
    with _DEFAULT_FACTORY_LOCK:
        if _DEFAULT_FACTORY is None:
            _DEFAULT_FACTORY = create_default_pipeline_factory()
        return _DEFAULT_FACTORY


def _cleanup_managed_temp_dir() -> None:
    """Remove the process-scoped Gradio RAM-backed temp directory on exit."""
    global _MANAGED_TEMP_DIR
    with _MANAGED_TEMP_LOCK:
        target = _MANAGED_TEMP_DIR
        _MANAGED_TEMP_DIR = None
    if target is not None:
        shutil.rmtree(target, ignore_errors=True)


def configure_gradio_temp_dir() -> Path | None:
    """Point GRADIO_TEMP_DIR at RAM-backed storage (/dev/shm) when available.

    Respects an explicit pre-set GRADIO_TEMP_DIR environment variable (the
    operator then owns its storage backing and permissions).
    """
    global _MANAGED_TEMP_DIR
    existing_env = os.environ.get("GRADIO_TEMP_DIR")
    if existing_env:
        return Path(existing_env)

    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK | os.X_OK):
        with _MANAGED_TEMP_LOCK:
            if _MANAGED_TEMP_DIR is None or not _MANAGED_TEMP_DIR.exists():
                _MANAGED_TEMP_DIR = Path(
                    tempfile.mkdtemp(prefix="faceroots-gradio-", dir=str(shm))
                )
                os.chmod(_MANAGED_TEMP_DIR, 0o700)
                atexit.register(_cleanup_managed_temp_dir)
            os.environ["GRADIO_TEMP_DIR"] = str(_MANAGED_TEMP_DIR)
            return _MANAGED_TEMP_DIR
    return None


def _resolve_gradio_cache_dir(demo: Any) -> Path | None:
    """Resolve Gradio's active upload cache dir with env/managed-dir fallbacks."""
    raw_cache = getattr(demo, "GRADIO_CACHE", None)
    if raw_cache:
        return Path(raw_cache)
    env_dir = os.environ.get("GRADIO_TEMP_DIR")
    if env_dir:
        return Path(env_dir)
    if _MANAGED_TEMP_DIR is not None:
        return _MANAGED_TEMP_DIR
    logger.warning(
        "Could not resolve Gradio temp cache directory; uploaded files may wait for "
        "delete_cache cleanup."
    )
    return None


def _extract_upload_paths(items: Sequence[Any]) -> list[Path]:
    """Extract filesystem Path objects from Gradio file upload entries."""
    paths: list[Path] = []
    for entry in items:
        if not entry:
            continue
        seq = entry if isinstance(entry, (list, tuple)) else [entry]
        for item in seq:
            raw: str | Path | None = None
            if isinstance(item, (str, Path)):
                raw = item
            elif isinstance(item, dict):
                raw = item.get("path") or item.get("name")
            elif hasattr(item, "name") and isinstance(getattr(item, "name", None), (str, Path)):
                raw = item.name
            if raw is not None:
                paths.append(Path(raw))
    return paths


def _cleanup_gradio_uploads(
    paths: Sequence[Any],
    cache_dir: Path | None,
    upload_file_set: set[str] | None = None,
) -> None:
    """Delete ephemeral uploaded files strictly inside Gradio's cache directory."""
    extracted = _extract_upload_paths(paths)
    if cache_dir is None:
        if extracted:
            logger.warning(
                "Skipping immediate upload cleanup for %d file(s): cache directory unknown.",
                len(extracted),
            )
        return
    try:
        cache_root = cache_dir.resolve()
    except OSError as exc:
        logger.warning("Could not resolve Gradio cache directory for cleanup: %s", exc)
        return

    for path in extracted:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if not resolved.is_relative_to(cache_root) or resolved == cache_root:
            continue
        try:
            resolved.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to delete ephemeral upload '%s': %s", resolved.name, exc)
        if upload_file_set is not None:
            upload_file_set.discard(str(path))
            upload_file_set.discard(str(resolved))
        parent = resolved.parent
        while parent != cache_root and parent.is_relative_to(cache_root):
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent

MAX_RELATIVES = 6
MAX_SUBJECTS = 4
MIN_RELATIVES_VISIBLE = 2
MIN_SUBJECTS_VISIBLE = 1

DEFAULT_RELATIVE_NAMES: tuple[str, ...] = (
    "Relative 1",
    "Relative 2",
    "Relative 3",
    "Relative 4",
    "Relative 5",
    "Relative 6",
)
DEFAULT_SUBJECT_NAMES: tuple[str, ...] = (
    "Person to Compare",
    "Person 2",
    "Person 3",
    "Person 4",
)

BADGE_BALANCED = "Balanced / Too close to call"
BADGE_LOW_MATCH = "Low overall resemblance"

SCORE_EXPLAINER_MD = """### How to read the scores

- **Calibrated Likeness (0–100%)**: Visual similarity relative to an empirical baseline of
  random unrelated faces (LFW) — **not** a DNA/genetic percentage or kinship probability.
- **Relative Percentage Split (sums to 100%)**: Compares only the relatives you uploaded
  against each other, so the split always totals 100% even when all matches are weak.
- **Badges**: **Balanced / Too close to call** appears when the top two relatives are too close
  to separate reliably. **Low overall resemblance** appears when no relative scores strongly
  above the unrelated-face baseline.
- **Multiple Photos (1–5)**: Uploading varied angles and lighting reduces noise without
  artificially inflating similarity.

### Behind the math

1. **Alignment & embeddings**: Each detected face is aligned with a 5-point Umeyama transform
   to a `112×112` RGB crop and encoded into a 512-D L2-normalized embedding vector.
2. **Unbiased multi-photo similarity**: For photo embedding sets $A$ and $B$, we compute the
   mean pairwise cosine similarity across all pairs:
   $$\\bar{c} = \\frac{1}{|A|\\,|B|} \\sum_{i,j} \\hat{a}_i \\cdot \\hat{b}_j$$
   Unlike comparing mean centroids, $\\mathbb{E}[\\bar{c}]$ does not grow as you add more photos.
3. **Baseline standardization (z-score)**: Scores are standardized against empirical LFW
   unrelated-pair statistics:
   $$z = \\frac{\\bar{c} - \\mu_{\\text{unrel}}}{\\sigma_{\\text{unrel}}}$$
4. **Calibrated likeness %**: A strictly monotonic logistic map converts $z$ into $(0, 100)$:
   $$\\text{likeness\\%} = \\frac{100}{1 + e^{-k(z - z_0)}}$$
5. **Relative split %**: Temperature-scaled softmax over the uploaded relatives' z-scores:
   $$\\text{split}_r = 100 \\cdot \\frac{e^{z_r / T}}{\\sum_j e^{z_j / T}}$$
   **Balanced** is triggered when $\\Delta z < \\text{balanced\\_delta\\_z}$ (top two relatives),
   and **Low overall resemblance** when $\\max(z) < \\text{low\\_match\\_min\\_z}$.
"""

_RELATIVE_COLORS: tuple[str, ...] = (
    "#2563eb",  # blue
    "#db2777",  # pink
    "#059669",  # emerald
    "#d97706",  # amber
    "#7c3aed",  # violet
    "#0891b2",  # cyan
)

PipelineFactory = Callable[[str], FamilySimilarityPipeline]

APP_CSS = """
.ff-banner {
    border-radius: 10px;
    padding: 12px 16px;
    margin: 6px 0;
    font-size: 0.94rem;
    line-height: 1.45;
}
.ff-privacy-banner {
    background: #ecfdf5;
    border: 1px solid #6ee7b7;
    color: #065f46;
}
.ff-license-ok {
    background: #eff6ff;
    border: 1px solid #93c5fd;
    color: #1e40af;
}
.ff-license-nc {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    color: #92400e;
}
.ff-warning-banner {
    background: #fffbeb;
    border: 1px solid #f59e0b;
    color: #78350f;
}
.ff-result-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 16px 18px;
    margin: 10px 0;
    color: #111827;
}
"""


def is_hosted_space() -> bool:
    """Return True when running inside a Hugging Face Space environment."""
    return bool(os.environ.get("SPACE_ID"))


def resolve_allowed_model_ids(
    allowed_model_ids: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Resolve and validate enabled model IDs for this deployment.

    Precedence:
    1. Explicit ``allowed_model_ids`` argument.
    2. ``FACEROOTS_ALLOWED_MODELS`` environment variable (comma-separated).
    3. ``(DEFAULT_MODEL_ID,)`` when running in a Hugging Face Space (``SPACE_ID`` set).
    4. All registered models in ``MODEL_SPECS`` for local execution.
    """
    raw_items: Sequence[str]
    if allowed_model_ids is not None:
        raw_items = allowed_model_ids
    elif "FACEROOTS_ALLOWED_MODELS" in os.environ:
        raw_items = os.environ["FACEROOTS_ALLOWED_MODELS"].split(",")
    elif is_hosted_space():
        return (DEFAULT_MODEL_ID,)
    else:
        return tuple(MODEL_SPECS.keys())

    resolved: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        model_id = str(item).strip()
        if not model_id:
            continue
        if model_id not in MODEL_SPECS:
            available = ", ".join(sorted(MODEL_SPECS))
            raise KeyError(f"Unknown model_id '{model_id}'. Available: {available}")
        if model_id not in seen:
            seen.add(model_id)
            resolved.append(model_id)

    if not resolved:
        raise ValueError("At least one valid model_id must be enabled.")
    return tuple(resolved)


def _model_choices(allowed_model_ids: Sequence[str] | None = None) -> list[tuple[str, str]]:
    """Return Gradio dropdown (label, value) pairs for allowed registered models."""
    allowed = tuple(MODEL_SPECS.keys()) if allowed_model_ids is None else allowed_model_ids
    return [(MODEL_SPECS[mid].display_name, mid) for mid in allowed]


def format_license_badge(model_id: str) -> str:
    """Render an HTML license notice badge for the selected model backbone."""
    spec = MODEL_SPECS.get(model_id)
    if spec is None:
        safe_id = html.escape(str(model_id))
        return (
            '<div class="ff-banner ff-warning-banner" '
            'style="background:#fef2f2;border:1px solid #fca5a5;color:#991b1b;'
            'border-radius:10px;padding:10px 14px;">'
            f"<strong>Unknown model:</strong> <code>{safe_id}</code>"
            "</div>"
        )

    safe_name = html.escape(spec.display_name)
    safe_license = html.escape(spec.license)
    if spec.commercial_ok:
        return (
            '<div class="ff-banner ff-license-ok" '
            'style="background:#eff6ff;border:1px solid #93c5fd;color:#1e40af;'
            'border-radius:10px;padding:10px 14px;font-size:0.9rem;">'
            f"<strong>Apache-2.0 · Commercial-safe:</strong> {safe_name} "
            f"(License: <code>{safe_license}</code>). Default recommended backbone."
            "</div>"
        )
    return (
        '<div class="ff-banner ff-license-nc" '
        'style="background:#fffbeb;border:1px solid #fcd34d;color:#92400e;'
        'border-radius:10px;padding:10px 14px;font-size:0.9rem;">'
        f"<strong>Non-commercial research only:</strong> {safe_name} "
        f"(License: <code>{safe_license}</code>). For PoC comparison and evaluation only."
        "</div>"
    )


def create_default_pipeline_factory(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    calibration_dir: Path = DEFAULT_CALIBRATION_DIR,
) -> PipelineFactory:
    """Return a lazy, thread-safe cached pipeline factory keyed by model_id.

    No weights are downloaded and no ONNX sessions are initialized until the
    returned callable is invoked for a specific ``model_id``.
    """
    cache: dict[str, FamilySimilarityPipeline] = {}
    lock = threading.Lock()

    def _get_pipeline(model_id: str) -> FamilySimilarityPipeline:
        if model_id not in MODEL_SPECS:
            available = ", ".join(sorted(MODEL_SPECS))
            raise KeyError(f"Unknown model_id '{model_id}'. Available: {available}")

        with lock:
            existing = cache.get(model_id)
            if existing is not None:
                return existing

            from face_roots.models.registry import create_detector, create_embedder
            from face_roots.scoring.calibration import load_calibration_profile

            detector = create_detector(model_id, cache_dir=cache_dir)
            embedder = create_embedder(model_id, cache_dir=cache_dir)
            profile = load_calibration_profile(model_id, calibration_dir=calibration_dir)
            pipeline = FamilySimilarityPipeline(
                detector=detector,
                embedder=embedder,
                calibration=profile,
            )
            cache[model_id] = pipeline
            return pipeline

    return _get_pipeline


def _image_to_rgb_array(image: Image.Image) -> np.ndarray:
    """Normalize a PIL Image (with EXIF rotation) into a contiguous uint8 RGB array."""
    try:
        transposed = ImageOps.exif_transpose(image)
    except Exception:
        transposed = image
    rgb = transposed.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    return np.ascontiguousarray(arr)


def _format_size_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _check_pixel_limit(width: int, height: int, max_pixels: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}.")
    if width * height > max_pixels:
        raise ValueError(
            f"Image dimensions ({width}x{height} = {width * height:,} px) exceed the "
            f"{max_pixels:,} pixel limit."
        )


def decode_image_to_rgb(
    item: Any,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> np.ndarray:
    """Decode an uploaded photo into an in-memory ``(H, W, 3)`` uint8 RGB NumPy array.

    Enforces ``max_bytes`` and ``max_pixels`` limits before full decoding.
    Supports raw ``bytes``/``bytearray``/``memoryview``, file paths (read into RAM
    immediately), file-like objects, Gradio file dicts, PIL images, and NumPy arrays.
    Never writes image data to disk.
    """
    if isinstance(item, np.ndarray):
        arr = item
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError(f"Unsupported image array shape: {arr.shape}")
        _check_pixel_limit(int(arr.shape[1]), int(arr.shape[0]), max_pixels)
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)

    if isinstance(item, Image.Image):
        _check_pixel_limit(item.width, item.height, max_pixels)
        return _image_to_rgb_array(item)

    if isinstance(item, dict):
        if "bytes" in item and item["bytes"] is not None:
            return decode_image_to_rgb(
                item["bytes"], max_bytes=max_bytes, max_pixels=max_pixels
            )
        if "path" in item and item["path"] is not None:
            return decode_image_to_rgb(
                item["path"], max_bytes=max_bytes, max_pixels=max_pixels
            )
        if "name" in item and item["name"] is not None:
            return decode_image_to_rgb(
                item["name"], max_bytes=max_bytes, max_pixels=max_pixels
            )
        raise ValueError("Unsupported file dictionary payload (missing bytes/path).")

    raw_bytes: bytes | None = None
    if isinstance(item, (bytes, bytearray, memoryview)):
        if len(item) > max_bytes:
            raise ValueError(
                f"Image file size ({_format_size_mb(len(item))}) exceeds the "
                f"{_format_size_mb(max_bytes)} limit."
            )
        raw_bytes = bytes(item)
    elif isinstance(item, (str, Path)):
        path = Path(item)
        if not path.is_file():
            raise ValueError(f"Image file not found: {path.name}")
        file_size = path.stat().st_size
        if file_size > max_bytes:
            raise ValueError(
                f"Image file size ({_format_size_mb(file_size)}) exceeds the "
                f"{_format_size_mb(max_bytes)} limit."
            )
        raw_bytes = path.read_bytes()
    elif hasattr(item, "read"):
        data = item.read(max_bytes + 1)
        if isinstance(data, (bytes, bytearray, memoryview)):
            if len(data) > max_bytes:
                raise ValueError(
                    f"Image file size exceeds the {_format_size_mb(max_bytes)} limit."
                )
            raw_bytes = bytes(data)
        else:
            raise ValueError("File-like upload did not return binary image bytes.")
    elif hasattr(item, "name") and isinstance(getattr(item, "name", None), (str, Path)):
        path = Path(item.name)
        if not path.is_file():
            raise ValueError(f"Image file not found: {path.name}")
        file_size = path.stat().st_size
        if file_size > max_bytes:
            raise ValueError(
                f"Image file size ({_format_size_mb(file_size)}) exceeds the "
                f"{_format_size_mb(max_bytes)} limit."
            )
        raw_bytes = path.read_bytes()
    else:
        raise ValueError(f"Unsupported upload type: {type(item).__name__}")

    if not raw_bytes:
        raise ValueError("Uploaded image file is empty.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            width, height = img.size
            _check_pixel_limit(width, height, max_pixels)
            img.load()
            return _image_to_rgb_array(img)
    except (
        Image.DecompressionBombError,
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        raise ValueError(f"Could not decode image: {exc}") from exc


def _normalize_label(raw_label: str | None, fallback: str) -> str:
    """Strip user-editable label and fall back to a default name when blank."""
    cleaned = (raw_label or "").strip()
    return cleaned if cleaned else fallback


def _slugify_id(prefix: str, index: int, label: str) -> str:
    """Build a deterministic person_id slug for internal tracking."""
    alnum = "".join(ch.lower() if ch.isalnum() else "_" for ch in label).strip("_")
    suffix = "_".join(part for part in alnum.split("_") if part) or f"p{index}"
    return f"{prefix}_{index}_{suffix}"


def _build_person_inputs(
    entries: Sequence[tuple[str, Sequence[Any] | None]],
    role_prefix: str,
    default_names: Sequence[str],
    pixel_budget: list[int] | None = None,
) -> tuple[list[PersonInput], list[str], list[str], dict[str, int]]:
    """Decode uploaded image lists into ``PersonInput`` objects.

    Returns ``(persons, skipped_notes, errors, input_counts)``.
    """
    persons: list[PersonInput] = []
    skipped_notes: list[str] = []
    errors: list[str] = []
    input_counts: dict[str, int] = {}

    for idx, (raw_label, files) in enumerate(entries, start=1):
        fallback = (
            default_names[idx - 1]
            if idx - 1 < len(default_names)
            else f"{role_prefix.title()} {idx}"
        )
        label = _normalize_label(raw_label, fallback)
        file_list = list(files) if files else []
        if not file_list:
            skipped_notes.append(f"{label}: no photos uploaded (skipped).")
            continue

        total_input = len(file_list)
        if total_input > MAX_PHOTOS_PER_PERSON:
            skipped_notes.append(
                f"{label}: using first {MAX_PHOTOS_PER_PERSON} of {total_input} photos"
            )
        considered_files = file_list[:MAX_PHOTOS_PER_PERSON]
        images_rgb: list[np.ndarray] = []
        for photo_idx, item in enumerate(considered_files, start=1):
            remaining = pixel_budget[0] if pixel_budget is not None else MAX_TOTAL_PIXELS_PER_RUN
            if pixel_budget is not None and remaining <= 0:
                errors.append(
                    f"{label} photo #{photo_idx}: unreadable image "
                    "(total image pixel budget exceeded)."
                )
                continue
            try:
                decoded = decode_image_to_rgb(
                    item,
                    max_pixels=min(MAX_IMAGE_PIXELS, remaining),
                )
            except Exception as exc:
                errors.append(f"{label} photo #{photo_idx}: unreadable image ({exc}).")
                continue
            if pixel_budget is not None:
                pixel_budget[0] -= int(decoded.shape[0] * decoded.shape[1])
            images_rgb.append(decoded)

        if not images_rgb:
            continue

        person_id = _slugify_id(role_prefix, idx, label)
        input_counts[person_id] = total_input
        persons.append(PersonInput(person_id=person_id, label=label, images_rgb=images_rgb))

    return persons, skipped_notes, errors, input_counts


def _format_warnings_html(warnings: Sequence[str]) -> str:
    """Render soft quality warnings as an HTML banner (empty string if none)."""
    if not warnings:
        return ""
    items_html = "".join(f"<li>{html.escape(w)}</li>" for w in warnings)
    return (
        '<div class="ff-banner ff-warning-banner" '
        'style="background:#fffbeb;border:1px solid #f59e0b;color:#78350f;'
        'border-radius:10px;padding:12px 16px;margin:6px 0;">'
        "<strong>Quality Warnings</strong>"
        f'<ul style="margin:6px 0 0 18px;padding:0;">{items_html}</ul>'
        "</div>"
    )


def _format_error_html(message: str) -> str:
    """Render a readable error banner without stack traces."""
    safe_msg = html.escape(message)
    return (
        '<div class="ff-banner" '
        'style="background:#fef2f2;border:1px solid #fca5a5;color:#991b1b;'
        'border-radius:10px;padding:12px 16px;margin:6px 0;">'
        f"<strong>Unable to complete comparison:</strong> {safe_msg}"
        "</div>"
    )


def _render_badges_html(result: ComparisonResult) -> str:
    """Render verdict pill badges for a single subject's ComparisonResult."""
    badges: list[str] = []
    if result.is_low_overall_match:
        badges.append(
            '<span style="display:inline-block;background:#fef2f2;color:#991b1b;'
            'border:1px solid #fca5a5;border-radius:999px;padding:3px 11px;'
            'font-size:0.82rem;font-weight:600;margin-left:6px;">'
            f"{html.escape(BADGE_LOW_MATCH)}</span>"
        )
    if result.is_balanced:
        badges.append(
            '<span style="display:inline-block;background:#fffbeb;color:#92400e;'
            'border:1px solid #fcd34d;border-radius:999px;padding:3px 11px;'
            'font-size:0.82rem;font-weight:600;margin-left:6px;">'
            f"{html.escape(BADGE_BALANCED)}</span>"
        )
    if not result.is_low_overall_match and not result.is_balanced and result.winner_label:
        safe_winner = html.escape(result.winner_label)
        badges.append(
            '<span style="display:inline-block;background:#ecfdf5;color:#065f46;'
            'border:1px solid #6ee7b7;border-radius:999px;padding:3px 11px;'
            'font-size:0.82rem;font-weight:600;margin-left:6px;">'
            f"Closest match: {safe_winner}</span>"
        )
    return "".join(badges)


def _render_results_html(results: Sequence[ComparisonResult]) -> str:
    """Render calibrated likeness bars and relative split bars for all subjects."""
    cards: list[str] = []
    for result in results:
        safe_subject = html.escape(result.subject_label)
        badges_html = _render_badges_html(result)

        color_map = {
            score.relative_id: _RELATIVE_COLORS[idx % len(_RELATIVE_COLORS)]
            for idx, score in enumerate(result.scores)
        }

        # Stacked relative split bar.
        split_segments: list[str] = []
        split_legend: list[str] = []
        for score in result.scores:
            color = color_map[score.relative_id]
            share = max(0.0, min(100.0, score.relative_share_pct))
            safe_rel = html.escape(score.label)
            seg_text = f"{share:.1f}%" if share >= 10.0 else ""
            split_segments.append(
                f'<div title="{safe_rel}: {share:.1f}%" '
                f'style="width:{share:.3f}%;background:{color};color:#ffffff;'
                "font-size:0.78rem;font-weight:600;display:flex;align-items:center;"
                'justify-content:center;overflow:hidden;white-space:nowrap;">'
                f"{seg_text}</div>"
            )
            split_legend.append(
                '<span style="display:inline-flex;align-items:center;gap:5px;'
                'margin-right:14px;font-size:0.85rem;color:#374151;">'
                f'<span style="display:inline-block;width:10px;height:10px;'
                f'border-radius:3px;background:{color};"></span>'
                f"<strong>{safe_rel}</strong>: {share:.1f}%</span>"
            )

        # Individual calibrated 0-100% likeness bars (sorted descending).
        ranked_scores = sorted(
            result.scores, key=lambda s: s.calibrated_likeness_pct, reverse=True
        )
        bar_rows: list[str] = []
        for score in ranked_scores:
            color = color_map[score.relative_id]
            likeness = max(0.0, min(100.0, score.calibrated_likeness_pct))
            safe_rel = html.escape(score.label)
            bar_rows.append(
                '<div style="margin:8px 0;">'
                '<div style="display:flex;justify-content:space-between;'
                'font-size:0.9rem;margin-bottom:3px;color:#1f2937;">'
                f"<span><strong>{safe_rel}</strong></span>"
                f"<span><strong>{likeness:.1f}%</strong> likeness "
                f'<span style="color:#6b7280;font-size:0.82rem;">'
                f"({score.relative_share_pct:.1f}% split)</span></span>"
                "</div>"
                '<div style="width:100%;height:14px;background:#f3f4f6;'
                'border-radius:999px;overflow:hidden;border:1px solid #e5e7eb;">'
                f'<div style="width:{likeness:.2f}%;height:100%;background:{color};'
                'border-radius:999px;"></div>'
                "</div>"
                "</div>"
            )

        cards.append(
            '<div class="ff-result-card" '
            'style="background:#ffffff;border:1px solid #e5e7eb;border-radius:12px;'
            'padding:16px 18px;margin:10px 0;color:#111827;">'
            '<div style="display:flex;flex-wrap:wrap;align-items:center;'
            'justify-content:space-between;gap:8px;margin-bottom:12px;'
            'border-bottom:1px solid #f3f4f6;padding-bottom:8px;">'
            f'<h3 style="margin:0;font-size:1.12rem;color:#111827;">{safe_subject}</h3>'
            f"<div>{badges_html}</div>"
            "</div>"
            '<div style="margin-bottom:14px;">'
            '<div style="font-size:0.82rem;font-weight:600;color:#4b5563;'
            'text-transform:uppercase;letter-spacing:0.03em;margin-bottom:5px;">'
            "Relative Percentage Split (sums to 100%)</div>"
            '<div style="display:flex;width:100%;height:26px;border-radius:8px;'
            'overflow:hidden;border:1px solid #e5e7eb;background:#f9fafb;">'
            f"{''.join(split_segments)}</div>"
            f'<div style="margin-top:6px;display:flex;flex-wrap:wrap;gap:4px;">'
            f"{''.join(split_legend)}</div>"
            "</div>"
            "<div>"
            '<div style="font-size:0.82rem;font-weight:600;color:#4b5563;'
            'text-transform:uppercase;letter-spacing:0.03em;margin-bottom:4px;">'
            "Calibrated Likeness Score (0–100% vs. unrelated baseline)</div>"
            f"{''.join(bar_rows)}"
            "</div>"
            "</div>"
        )

    return "".join(cards)


def _collect_gallery_items(results: Sequence[ComparisonResult]) -> list[tuple[np.ndarray, str]]:
    """Build ``(112x112 RGB crop, caption)`` items for subjects and deduplicated relatives."""
    gallery: list[tuple[np.ndarray, str]] = []
    seen_relatives: set[str] = set()

    for result in results:
        for idx, crop in enumerate(result.subject_embedding.aligned_crops, start=1):
            caption = f"{result.subject_label} (photo {idx})"
            gallery.append((np.ascontiguousarray(crop, dtype=np.uint8), caption))

    for result in results:
        for rel_emb in result.relative_embeddings:
            if rel_emb.person_id in seen_relatives:
                continue
            seen_relatives.add(rel_emb.person_id)
            for idx, crop in enumerate(rel_emb.aligned_crops, start=1):
                caption = f"{rel_emb.label} (photo {idx})"
                gallery.append((np.ascontiguousarray(crop, dtype=np.uint8), caption))

    return gallery


def _render_crops_html(gallery_items: Sequence[tuple[np.ndarray, str]]) -> str:
    """Render aligned 112x112 RGB face crops inline as base64 data URIs (zero disk writes)."""
    if not gallery_items:
        return ""

    tiles: list[str] = []
    for crop, caption in gallery_items:
        arr = np.ascontiguousarray(crop, dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        safe_caption = html.escape(caption)
        tiles.append(
            '<figure style="margin:0;text-align:center;width:128px;">'
            f'<img src="data:image/png;base64,{b64}" width="112" height="112" '
            f'alt="{safe_caption}" '
            'style="width:112px;height:112px;object-fit:contain;border-radius:8px;'
            'border:1px solid #e5e7eb;background:#f9fafb;display:block;margin:0 auto;" />'
            f'<figcaption style="font-size:0.78rem;color:#374151;margin-top:4px;'
            f'overflow-wrap:anywhere;">{safe_caption}</figcaption>'
            "</figure>"
        )

    return (
        '<div style="margin:10px 0;">'
        '<div style="font-size:0.85rem;font-weight:600;color:#374151;margin-bottom:8px;">'
        "Aligned Face Crops (112×112 RGB)</div>"
        '<div style="display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start;">'
        f"{''.join(tiles)}"
        "</div>"
        "</div>"
    )


def _dedupe_warnings(
    results: Sequence[ComparisonResult],
    extra_notes: Sequence[str] = (),
) -> list[str]:
    """Preserve order while deduplicating shared relative warnings across multiple subjects."""
    ordered: list[str] = []
    seen: set[str] = set()
    for note in extra_notes:
        if note not in seen:
            seen.add(note)
            ordered.append(note)
    for result in results:
        for warning in result.warnings:
            if warning not in seen:
                seen.add(warning)
                ordered.append(warning)
    return ordered


def _format_debug_markdown(
    results: Sequence[ComparisonResult],
    profile: CalibrationProfile,
    input_counts: dict[str, int] | None = None,
) -> str:
    """Format raw cosine similarity, z-score, photo counts, and CalibrationProfile stats."""
    lines: list[str] = [
        "### Active Calibration Profile",
        "",
        "| Parameter | Value |",
        "| :--- | :--- |",
        f"| `model_id` | `{profile.model_id}` |",
        f"| `mu_unrel` | `{profile.mu_unrel:.6f}` |",
        f"| `sigma_unrel` | `{profile.sigma_unrel:.6f}` |",
        f"| `logistic_midpoint_z` | `{profile.logistic_midpoint_z:.4f}` |",
        f"| `logistic_slope` | `{profile.logistic_slope:.4f}` |",
        f"| `softmax_temperature` | `{profile.softmax_temperature:.4f}` |",
        f"| `balanced_delta_z` | `{profile.balanced_delta_z:.4f}` |",
        f"| `low_match_min_z` | `{profile.low_match_min_z:.4f}` |",
        f"| `num_pairs` | `{profile.num_pairs}` |",
        "",
        "### Per-Subject Raw Scores",
        "",
    ]

    for result in results:
        lines.extend(
            [
                f"#### {result.subject_label}",
                "",
                "| Relative | Raw Cosine | z-score | Calibrated Likeness | Relative Share |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for score in result.scores:
            lines.append(
                f"| {score.label} | {score.raw_cosine:.6f} | {score.z_score:.4f} "
                f"| {score.calibrated_likeness_pct:.2f}% | {score.relative_share_pct:.2f}% |"
            )
        lines.append("")

    lines.extend(
        [
            "### Photo Counts",
            "",
            "| Person | Role | Photos Used | Photos Input |",
            "| :--- | :--- | ---: | ---: |",
        ]
    )
    seen_people: list[tuple[str, PersonEmbedding]] = []
    seen_ids: set[str] = set()
    for result in results:
        if result.subject_embedding.person_id not in seen_ids:
            seen_ids.add(result.subject_embedding.person_id)
            seen_people.append(("Subject", result.subject_embedding))
    for result in results:
        for rel_emb in result.relative_embeddings:
            if rel_emb.person_id not in seen_ids:
                seen_ids.add(rel_emb.person_id)
                seen_people.append(("Relative", rel_emb))

    for role, emb in seen_people:
        shown_input = (
            input_counts.get(emb.person_id, emb.num_photos_input)
            if input_counts is not None
            else emb.num_photos_input
        )
        lines.append(
            f"| {emb.label} | {role} | {emb.num_photos_used} | {shown_input} |"
        )

    return "\n".join(lines)


def run_comparison(
    model_id: str,
    relatives_input: Sequence[tuple[str, Sequence[Any] | None]],
    subjects_input: Sequence[tuple[str, Sequence[Any] | None]],
    pipeline_factory: PipelineFactory,
    *,
    allowed_model_ids: Sequence[str] | None = None,
) -> tuple[str, str, str, list[tuple[np.ndarray, str]], str]:
    """Execute a full in-memory comparison and return UI output values.

    Returns ``(status_md, results_html, warnings_html, gallery_items, debug_md)``.
    All user-input, decoding, and pipeline errors are caught and converted into
    readable UI messages without raising unhandled tracebacks.
    """
    if model_id not in MODEL_SPECS:
        msg = f"Unknown model '{model_id}'. Choose one of: {', '.join(sorted(MODEL_SPECS))}."
        return f"**Error:** {msg}", _format_error_html(msg), "", [], ""
    if allowed_model_ids is not None and model_id not in set(allowed_model_ids):
        enabled = ", ".join(allowed_model_ids)
        msg = f"Model '{model_id}' is not enabled in this deployment. Enabled: {enabled}."
        return f"**Error:** {msg}", _format_error_html(msg), "", [], ""

    pixel_budget = [MAX_TOTAL_PIXELS_PER_RUN]
    relatives, rel_skipped, rel_errors, rel_counts = _build_person_inputs(
        relatives_input,
        role_prefix="relative",
        default_names=DEFAULT_RELATIVE_NAMES,
        pixel_budget=pixel_budget,
    )
    subjects, subject_skipped, subject_errors, subject_counts = _build_person_inputs(
        subjects_input,
        role_prefix="subject",
        default_names=DEFAULT_SUBJECT_NAMES,
        pixel_budget=pixel_budget,
    )

    decode_errors = [*rel_errors, *subject_errors]
    if not relatives:
        if decode_errors:
            msg = " ".join(decode_errors)
            return (
                f"**Error:** {len(decode_errors)} unreadable image(s).",
                _format_error_html(msg),
                _format_warnings_html(decode_errors),
                [],
                "",
            )
        msg = "Please upload at least 1 photo for at least 1 relative (e.g., Relative 1)."
        return f"**Error:** {msg}", _format_error_html(msg), "", [], ""

    if not subjects:
        if decode_errors:
            msg = " ".join(decode_errors)
            return (
                f"**Error:** {len(decode_errors)} unreadable image(s).",
                _format_error_html(msg),
                _format_warnings_html(decode_errors),
                [],
                "",
            )
        msg = "Please upload at least 1 photo for at least 1 person to compare."
        return f"**Error:** {msg}", _format_error_html(msg), "", [], ""

    try:
        pipeline = pipeline_factory(model_id)
    except FileNotFoundError as exc:
        msg = (
            f"Model weights for '{model_id}' are not available locally ({exc}). "
            f"Run: `uv run python scripts/prefetch_models.py --model {model_id}`."
        )
        return (
            f"**Error:** Missing model weights for `{model_id}`.",
            _format_error_html(msg),
            "",
            [],
            "",
        )
    except Exception as exc:
        msg = f"Failed to initialize model '{model_id}': {exc}"
        return f"**Error:** {msg}", _format_error_html(msg), "", [], ""

    try:
        if len(subjects) == 1:
            results = [pipeline.compare(subjects[0], relatives)]
        else:
            results = pipeline.compare_many(subjects, relatives)
    except ValueError as exc:
        msg = str(exc)
        warning_list = [msg] if "no detectable faces" in msg.lower() else []
        return (
            f"**Error:** {msg}",
            _format_error_html(msg),
            _format_warnings_html(warning_list),
            [],
            "",
        )
    except Exception as exc:
        msg = f"Unexpected inference error: {exc}"
        return f"**Error:** {msg}", _format_error_html(msg), "", [], ""

    if not results:
        msg = "No comparison results were produced."
        return (
            f"**Error:** {msg}",
            _format_error_html(msg),
            _format_warnings_html(decode_errors),
            [],
            "",
        )

    active_notes = [
        *decode_errors,
        *(n for n in (*rel_skipped, *subject_skipped) if "no photos uploaded" not in n),
    ]
    if pipeline.calibration.num_pairs == 0:
        active_notes.append(
            f"Using fallback default calibration for '{model_id}' (num_pairs=0); "
            "calibrated likeness percentages may be inaccurate."
        )
    warnings = _dedupe_warnings(results, extra_notes=active_notes)
    results_html = _render_results_html(results)
    warnings_html = _format_warnings_html(warnings)
    gallery_items = _collect_gallery_items(results)
    debug_md = _format_debug_markdown(
        results,
        pipeline.calibration,
        input_counts={**rel_counts, **subject_counts},
    )

    spec = MODEL_SPECS[model_id]
    num_relatives_used = len(results[0].relative_embeddings)
    status_md = (
        f"Compared **{len(results)}** person(s) against **{num_relatives_used}** relative(s) "
        f"using **{spec.display_name}** (ephemeral CPU inference; uploads deleted after scoring)."
    )
    return status_md, results_html, warnings_html, gallery_items, debug_md


@_maybe_zero_gpu_decorator(duration=60)
def _run_default_comparison_on_device(
    model_id: str,
    relatives_input: list[tuple[str, list[Any] | None]],
    subjects_input: list[tuple[str, list[Any] | None]],
    allowed_model_ids: tuple[str, ...],
) -> tuple[str, str, str, list[tuple[np.ndarray, str]], str]:
    """Top-level pickle-safe comparison runner for HF ZeroGPU worker processes."""
    # Avoid reusing a cached CUDA session across ZeroGPU allocations; weights stay
    # prefetched on disk outside the GPU call.
    factory = (
        create_default_pipeline_factory()
        if os.environ.get("SPACES_ZERO_GPU") == "1"
        else _get_default_pipeline_factory()
    )
    return run_comparison(
        model_id=model_id,
        relatives_input=relatives_input,
        subjects_input=subjects_input,
        pipeline_factory=factory,
        allowed_model_ids=allowed_model_ids,
    )


def _update_slot_visibility(count: int, max_slots: int) -> list[dict[str, Any]]:
    """Return Gradio visibility updates for slot containers 0..max_slots-1."""
    clamped = max(1, min(max_slots, count))
    return [gr.update(visible=(idx < clamped)) for idx in range(max_slots)]


def build_app(
    pipeline_factory: PipelineFactory | None = None,
    *,
    allowed_model_ids: Sequence[str] | None = None,
    show_public_space_notice: bool | None = None,
) -> gr.Blocks:
    """Construct the Gradio PoC interface without loading model weights."""
    configure_gradio_temp_dir()
    allowed = resolve_allowed_model_ids(allowed_model_ids)
    default_model = DEFAULT_MODEL_ID if DEFAULT_MODEL_ID in allowed else allowed[0]
    show_notice = (
        is_hosted_space() if show_public_space_notice is None else show_public_space_notice
    )

    with gr.Blocks(
        title="FaceRoots — Family Resemblance PoC",
        delete_cache=_GRADIO_DELETE_CACHE,
    ) as demo:
        demo.max_file_size = MAX_UPLOAD_BYTES
        gr.Markdown("# FaceRoots — Family Resemblance PoC")
        gr.Markdown(
            "Compare any person against 2 or more relatives (parents, grandparents, siblings, "
            "aunts/uncles) using 1–5 photos per person."
        )
        gr.HTML(
            '<div class="ff-banner ff-privacy-banner" '
            'style="background:#ecfdf5;border:1px solid #6ee7b7;color:#065f46;'
            'border-radius:10px;padding:12px 16px;margin:4px 0 10px 0;">'
            "<strong>Ephemeral Privacy Design:</strong> "
            "The web interface stores temporary uploads in RAM-backed storage "
            "(<code>/dev/shm</code> when available) and deletes them immediately after each run "
            "(with a ~1–2 min cleanup backstop for unsubmitted uploads). Inference runs on CPU "
            "via pure ONNX, renders "
            "aligned face crops inline without saving crop files, and discards image arrays "
            "after scoring. When hosted remotely, photos are sent to that server for ephemeral "
            "processing."
            "</div>"
        )
        if show_notice:
            gr.HTML(
                '<div class="ff-banner ff-warning-banner" '
                'style="background:#fffbeb;border:1px solid #f59e0b;color:#78350f;'
                'border-radius:10px;padding:12px 16px;margin:4px 0 10px 0;">'
                "<strong>Public Space Notice:</strong> "
                "This hosted demo processes uploads ephemerally on the server CPU. "
                "For private, sensitive, or children's photos, please run FaceRoots locally "
                "(<code>uv run python app/gradio_app.py</code>) instead of uploading them to a "
                "public Space."
                "</div>"
            )
        gr.Markdown(
            "*Note:* Scores reflect visual similarity and can be influenced by age and gender "
            "similarity."
        )

        dropdown_info = (
            "Hosted deployment uses commercial-safe Apache-2.0 AuraFace only."
            if len(allowed) == 1 and allowed[0] == "auraface_v1"
            else (
                "Switch between commercial-safe Apache-2.0 AuraFace "
                "and research-only buffalo_l."
                if len(allowed) > 1
                else f"Enabled backbone: {MODEL_SPECS[default_model].display_name}."
            )
        )
        with gr.Row():
            model_dropdown = gr.Dropdown(
                choices=_model_choices(allowed),
                value=default_model,
                interactive=(len(allowed) > 1),
                label="Model Backbone",
                info=dropdown_info,
                scale=2,
            )
            license_badge = gr.HTML(
                value=format_license_badge(default_model),
                elem_id="license-badge",
            )

        model_dropdown.change(
            fn=format_license_badge,
            inputs=[model_dropdown],
            outputs=[license_badge],
        )

        subject_count_state = gr.State(value=MIN_SUBJECTS_VISIBLE)
        rel_count_state = gr.State(value=MIN_RELATIVES_VISIBLE)

        gr.Markdown(
            f"## 1. Person(s) to Compare (upload 1–{MAX_PHOTOS_PER_PERSON} photos per person, "
            f"up to {MAX_SUBJECTS} people)"
        )
        with gr.Row():
            add_subject_btn = gr.Button("+ Add Person", size="sm")
            rem_subject_btn = gr.Button("- Remove Last Person", size="sm")

        subject_groups: list[gr.Group] = []
        subject_name_inputs: list[gr.Textbox] = []
        subject_file_inputs: list[gr.File] = []

        for idx in range(MAX_SUBJECTS):
            default_name = DEFAULT_SUBJECT_NAMES[idx]
            with gr.Group(visible=(idx < MIN_SUBJECTS_VISIBLE)) as group:
                with gr.Row():
                    name_box = gr.Textbox(
                        value=default_name,
                        label=(
                            "Person to Compare Name" if idx == 0 else f"Person {idx + 1} Name"
                        ),
                        placeholder=default_name,
                        scale=1,
                    )
                    file_box = gr.File(
                        file_count="multiple",
                        file_types=["image"],
                        type="filepath",
                        label=f"Photos (1–{MAX_PHOTOS_PER_PERSON}, extra ignored)",
                        scale=3,
                    )
            subject_groups.append(group)
            subject_name_inputs.append(name_box)
            subject_file_inputs.append(file_box)

        gr.Markdown(
            f"## 2. Relatives to Compare Against (upload 1–{MAX_PHOTOS_PER_PERSON} photos per "
            "relative — e.g., parents, grandparents, siblings, aunts/uncles; "
            f"up to {MAX_RELATIVES} relatives)"
        )
        with gr.Row():
            add_rel_btn = gr.Button("+ Add Relative", size="sm")
            rem_rel_btn = gr.Button("- Remove Last Relative", size="sm")

        rel_groups: list[gr.Group] = []
        rel_name_inputs: list[gr.Textbox] = []
        rel_file_inputs: list[gr.File] = []

        for idx in range(MAX_RELATIVES):
            default_name = DEFAULT_RELATIVE_NAMES[idx]
            with gr.Group(visible=(idx < MIN_RELATIVES_VISIBLE)) as group:
                with gr.Row():
                    name_box = gr.Textbox(
                        value=default_name,
                        label=f"Relative {idx + 1} Name",
                        placeholder=default_name,
                        scale=1,
                    )
                    file_box = gr.File(
                        file_count="multiple",
                        file_types=["image"],
                        type="filepath",
                        label=f"Photos (1–{MAX_PHOTOS_PER_PERSON}, extra ignored)",
                        scale=3,
                    )
            rel_groups.append(group)
            rel_name_inputs.append(name_box)
            rel_file_inputs.append(file_box)

        compare_btn = gr.Button("Compare Faces", variant="primary", size="lg")

        status_md = gr.Markdown(value="Upload photos above and click **Compare Faces**.")
        warnings_html = gr.HTML(value="")
        results_html = gr.HTML(value="")
        crops_html = gr.HTML(value="", elem_id="aligned-crops")

        with gr.Accordion("How to read these scores (and the math)", open=False):
            gr.Markdown(
                value=SCORE_EXPLAINER_MD,
                latex_delimiters=[
                    {"left": "$$", "right": "$$", "display": True},
                    {"left": "$", "right": "$", "display": False},
                ],
            )

        with gr.Accordion("Advanced / Debug", open=False):
            debug_md = gr.Markdown(
                value=(
                    "Run a comparison to inspect raw cosine similarities, z-scores, photo counts, "
                    "and active `CalibrationProfile` statistics."
                )
            )

        def _add_subject(current: int) -> tuple[Any, ...]:
            new_count = min(MAX_SUBJECTS, current + 1)
            return (new_count, *_update_slot_visibility(new_count, MAX_SUBJECTS))

        def _remove_subject(current: int) -> tuple[Any, ...]:
            new_count = max(MIN_SUBJECTS_VISIBLE, current - 1)
            return (new_count, *_update_slot_visibility(new_count, MAX_SUBJECTS))

        def _add_relative(current: int) -> tuple[Any, ...]:
            new_count = min(MAX_RELATIVES, current + 1)
            return (new_count, *_update_slot_visibility(new_count, MAX_RELATIVES))

        def _remove_relative(current: int) -> tuple[Any, ...]:
            new_count = max(MIN_RELATIVES_VISIBLE, current - 1)
            return (new_count, *_update_slot_visibility(new_count, MAX_RELATIVES))

        add_subject_btn.click(
            fn=_add_subject,
            inputs=[subject_count_state],
            outputs=[subject_count_state, *subject_groups],
        )
        rem_subject_btn.click(
            fn=_remove_subject,
            inputs=[subject_count_state],
            outputs=[subject_count_state, *subject_groups],
        )
        add_rel_btn.click(
            fn=_add_relative,
            inputs=[rel_count_state],
            outputs=[rel_count_state, *rel_groups],
        )
        rem_rel_btn.click(
            fn=_remove_relative,
            inputs=[rel_count_state],
            outputs=[rel_count_state, *rel_groups],
        )

        def _handle_compare(
            model_id: str,
            subject_visible: int,
            rel_visible: int,
            *values: Any,
        ) -> tuple[Any, ...]:
            idx = 0
            subject_names = values[idx : idx + MAX_SUBJECTS]
            idx += MAX_SUBJECTS
            subject_files = values[idx : idx + MAX_SUBJECTS]
            idx += MAX_SUBJECTS
            rel_names = values[idx : idx + MAX_RELATIVES]
            idx += MAX_RELATIVES
            rel_files = values[idx : idx + MAX_RELATIVES]

            subjects_input = [
                (str(subject_names[i]), subject_files[i])
                for i in range(max(MIN_SUBJECTS_VISIBLE, min(MAX_SUBJECTS, subject_visible)))
            ]
            relatives_input = [
                (str(rel_names[i]), rel_files[i])
                for i in range(max(MIN_RELATIVES_VISIBLE, min(MAX_RELATIVES, rel_visible)))
            ]
            all_upload_items = (*subject_files, *rel_files)
            try:
                if pipeline_factory is None:
                    status, results, warns, gallery_items, debug = (
                        _run_default_comparison_on_device(
                            model_id=model_id,
                            relatives_input=relatives_input,
                            subjects_input=subjects_input,
                            allowed_model_ids=allowed,
                        )
                    )
                else:
                    status, results, warns, gallery_items, debug = run_comparison(
                        model_id=model_id,
                        relatives_input=relatives_input,
                        subjects_input=subjects_input,
                        pipeline_factory=pipeline_factory,
                        allowed_model_ids=allowed,
                    )
                crops = _render_crops_html(gallery_items)
            finally:
                cache_path = _resolve_gradio_cache_dir(demo)
                upload_set = getattr(demo, "upload_file_set", None)
                _cleanup_gradio_uploads(
                    all_upload_items,
                    cache_dir=cache_path,
                    upload_file_set=upload_set,
                )

            cleared_files = tuple(
                gr.update(value=None) for _ in range(MAX_SUBJECTS + MAX_RELATIVES)
            )
            return (status, results, warns, crops, debug, *cleared_files)

        compare_btn.click(
            fn=_handle_compare,
            inputs=[
                model_dropdown,
                subject_count_state,
                rel_count_state,
                *subject_name_inputs,
                *subject_file_inputs,
                *rel_name_inputs,
                *rel_file_inputs,
            ],
            outputs=[
                status_md,
                results_html,
                warnings_html,
                crops_html,
                debug_md,
                *subject_file_inputs,
                *rel_file_inputs,
            ],
        )

    return demo


def main(
    *,
    allowed_model_ids: Sequence[str] | None = None,
    prefetch_default_model: bool = False,
    show_public_space_notice: bool | None = None,
) -> None:
    """Launch the Gradio PoC server with RAM-backed temp storage and upload limits."""
    configure_gradio_temp_dir()
    allowed = resolve_allowed_model_ids(allowed_model_ids)
    default_model = DEFAULT_MODEL_ID if DEFAULT_MODEL_ID in allowed else allowed[0]

    if prefetch_default_model or os.environ.get("FACEROOTS_PREFETCH_MODELS") == "1":
        try:
            from face_roots.models.registry import ensure_model_files

            logger.info("Prefetching model weights for '%s' ...", default_model)
            ensure_model_files(default_model, cache_dir=DEFAULT_CACHE_DIR)
        except Exception as exc:
            logger.warning(
                "Startup prefetch failed for '%s': %s (will retry lazily on first comparison).",
                default_model,
                exc,
            )

    is_main_thread = threading.current_thread() is threading.main_thread()
    prev_sigterm: Any = None
    if is_main_thread:
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_sigterm(signum: int, _frame: Any) -> None:
            _cleanup_managed_temp_dir()
            raise SystemExit(128 + signum)

        signal.signal(signal.SIGTERM, _handle_sigterm)

    demo = build_app(
        allowed_model_ids=allowed,
        show_public_space_notice=show_public_space_notice,
    )
    launch_kwargs: dict[str, Any] = {
        "css": APP_CSS,
        "max_file_size": MAX_UPLOAD_BYTES,
    }
    if is_hosted_space():
        launch_kwargs["ssr_mode"] = False
    try:
        demo.launch(**launch_kwargs)
    finally:
        if is_main_thread:
            signal.signal(
                signal.SIGTERM,
                prev_sigterm if prev_sigterm is not None else signal.SIG_DFL,
            )
        _cleanup_managed_temp_dir()


if __name__ == "__main__":
    main()
