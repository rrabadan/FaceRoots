"""Model registry and download helpers for auraface_v1 and buffalo_l."""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from familiar_faces.config import DEFAULT_CACHE_DIR, MODEL_SPECS, ModelSpec
from familiar_faces.models.detector import SCRFDDetector
from familiar_faces.models.embedder import OnnxFaceEmbedder

_DOWNLOAD_CHUNK_BYTES = 1024 * 1024


def list_models() -> list[ModelSpec]:
    """Return all registered model specifications."""
    return list(MODEL_SPECS.values())


def get_model_spec(model_id: str) -> ModelSpec:
    """Look up a registered ModelSpec by model_id."""
    if model_id not in MODEL_SPECS:
        available = ", ".join(sorted(MODEL_SPECS))
        raise KeyError(f"Unknown model_id '{model_id}'. Available: {available}")
    return MODEL_SPECS[model_id]


def _is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _ensure_hf_file(repo_id: str, filename: str, dest_dir: Path) -> Path:
    """Download a single ONNX file from a Hugging Face repo into dest_dir/<filename>."""
    target_path = dest_dir / filename
    if _is_nonempty_file(target_path):
        return target_path

    from huggingface_hub import hf_hub_download, list_repo_files
    from huggingface_hub.utils import EntryNotFoundError

    try:
        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                local_dir=str(dest_dir),
            )
        )
    except (EntryNotFoundError, FileNotFoundError):
        repo_files = list_repo_files(repo_id=repo_id)
        matches = [entry for entry in repo_files if PurePosixPath(entry).name == filename]
        if not matches:
            raise FileNotFoundError(
                f"Could not find '{filename}' in Hugging Face repository '{repo_id}'"
            ) from None
        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=matches[0],
                local_dir=str(dest_dir),
            )
        )

    if not _is_nonempty_file(downloaded):
        raise RuntimeError(f"Downloaded file for '{filename}' is missing or empty: {downloaded}")

    if downloaded.resolve() != target_path.resolve():
        with tempfile.NamedTemporaryFile(dir=dest_dir, delete=False, suffix=".tmp") as tmp_file:
            tmp_path = Path(tmp_file.name)
        try:
            shutil.copy2(downloaded, tmp_path)
            os.replace(tmp_path, target_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    if not _is_nonempty_file(target_path):
        raise RuntimeError(f"Expected cached model file is missing or empty: {target_path}")
    return target_path


def _download_url_to_file(url: str, dest_path: Path) -> None:
    """Stream an HTTPS URL into dest_path atomically."""
    if not url.startswith("https://"):
        raise ValueError(f"Refusing to download model archive from non-HTTPS URL: {url}")

    with tempfile.NamedTemporaryFile(dir=dest_path.parent, delete=False, suffix=".zip.tmp") as tmp:
        tmp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(url) as response:
                while True:
                    chunk = response.read(_DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    tmp.write(chunk)
        except Exception:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
            raise
    os.replace(tmp_path, dest_path)


def _validate_zip_member_path(member_name: str) -> PurePosixPath:
    """Reject absolute paths or parent-directory traversal entries in zip archives."""
    normalized = member_name.replace("\\", "/")
    path = PurePosixPath(normalized)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe path in zip archive: {member_name!r}")
    # Reject Windows drive-letter prefixes such as "C:foo".
    if len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha():
        raise ValueError(f"Unsafe path in zip archive: {member_name!r}")
    return path


def _extract_required_onnx_from_zip(
    zip_path: Path,
    dest_dir: Path,
    required_filenames: tuple[str, ...],
) -> None:
    """Safely extract only the requested ONNX filenames from zip_path into dest_dir."""
    dest_root = dest_dir.resolve()
    needed = set(required_filenames)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member_path = _validate_zip_member_path(info.filename)
            if info.is_dir():
                continue

            filename = member_path.name
            if filename not in needed:
                continue

            target_path = (dest_dir / filename).resolve()
            if not target_path.is_relative_to(dest_root):
                raise ValueError(f"Unsafe extraction target for zip member: {info.filename!r}")

            with tempfile.NamedTemporaryFile(dir=dest_dir, delete=False, suffix=".tmp") as tmp:
                tmp_path = Path(tmp.name)
                try:
                    with zf.open(info, "r") as src:
                        shutil.copyfileobj(src, tmp)
                except Exception:
                    tmp.close()
                    tmp_path.unlink(missing_ok=True)
                    raise
            os.replace(tmp_path, target_path)

    missing = [name for name in required_filenames if not _is_nonempty_file(dest_dir / name)]
    if missing:
        raise FileNotFoundError(
            f"Archive {zip_path.name} is missing required non-empty files: {', '.join(missing)}"
        )


def ensure_model_files(
    model_id: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> tuple[Path, Path]:
    """Download detector and embedder ONNX weights for model_id if missing.

    Returns (detector_onnx_path, embedder_onnx_path).
    """
    spec = get_model_spec(model_id)
    model_dir = Path(cache_dir) / spec.model_id
    det_path = model_dir / spec.detector_filename
    emb_path = model_dir / spec.embedder_filename

    if _is_nonempty_file(det_path) and _is_nonempty_file(emb_path):
        return det_path, emb_path

    model_dir.mkdir(parents=True, exist_ok=True)

    if spec.source_type == "huggingface":
        det_path = _ensure_hf_file(spec.source_id, spec.detector_filename, model_dir)
        emb_path = _ensure_hf_file(spec.source_id, spec.embedder_filename, model_dir)
        return det_path, emb_path

    if spec.source_type == "github_zip":
        zip_path = model_dir / f".{spec.model_id}.download.zip"
        try:
            _download_url_to_file(spec.source_id, zip_path)
            _extract_required_onnx_from_zip(
                zip_path=zip_path,
                dest_dir=model_dir,
                required_filenames=(spec.detector_filename, spec.embedder_filename),
            )
        finally:
            zip_path.unlink(missing_ok=True)
        return det_path, emb_path

    raise ValueError(f"Unsupported model source_type: {spec.source_type!r}")


def create_detector(
    model_id: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    score_thresh: float = 0.5,
    nms_thresh: float = 0.4,
) -> SCRFDDetector:
    """Create a SCRFDDetector backed by the model pack's detector ONNX file."""
    det_path, _ = ensure_model_files(model_id, cache_dir=cache_dir)
    return SCRFDDetector(onnx_path=det_path, score_thresh=score_thresh, nms_thresh=nms_thresh)


def create_embedder(
    model_id: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> OnnxFaceEmbedder:
    """Create an OnnxFaceEmbedder backed by the model pack's recognition ONNX file."""
    spec = get_model_spec(model_id)
    _, emb_path = ensure_model_files(model_id, cache_dir=cache_dir)
    return OnnxFaceEmbedder(
        model_id=spec.model_id,
        onnx_path=emb_path,
        input_channel_order=spec.input_channel_order,
    )
