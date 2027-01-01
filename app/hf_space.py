"""Hugging Face Space entrypoint for FaceRoots (AuraFace-v1 Apache-2.0 only)."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# ZeroGPU requires `spaces` to be imported before `gradio`.
if os.environ.get("SPACES_ZERO_GPU") == "1":
    try:
        import spaces as _spaces  # noqa: F401
    except ImportError:
        logging.getLogger(__name__).warning(
            "SPACES_ZERO_GPU=1 is set but 'spaces' could not be imported."
        )

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"

for _path in (str(_SRC_DIR), str(_REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from app.gradio_app import main as launch_gradio_app  # noqa: E402
from face_roots.config import DEFAULT_MODEL_ID  # noqa: E402

SPACE_ALLOWED_MODELS: tuple[str, ...] = (DEFAULT_MODEL_ID,)


def launch_space() -> None:
    """Prefetch Apache-2.0 AuraFace-v1 and launch the Space UI with public notice."""
    # Pass allowed_model_ids explicitly so FACEROOTS_ALLOWED_MODELS cannot re-enable
    # non-commercial models on the hosted Space.
    launch_gradio_app(
        allowed_model_ids=SPACE_ALLOWED_MODELS,
        prefetch_default_model=True,
        show_public_space_notice=True,
    )


if __name__ == "__main__":
    launch_space()
