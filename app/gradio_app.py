"""Gradio 5 PoC entrypoint stub (full UI implemented in WS-3)."""

from __future__ import annotations

import gradio as gr

from familiar_faces.config import DEFAULT_MODEL_ID, MODEL_SPECS


def build_app() -> gr.Blocks:
    """Construct the Gradio app without downloading model weights at import time."""
    choices = [(spec.display_name, spec.model_id) for spec in MODEL_SPECS.values()]
    with gr.Blocks(title="FamiliarFaces PoC") as demo:
        gr.Markdown("# FamiliarFaces — Lean PoC Skeleton")
        gr.Markdown(
            "Milestone 1 placeholder UI. Full multi-photo upload, aligned face previews, "
            "and calibrated scoring are implemented in WS-3."
        )
        gr.Dropdown(choices=choices, value=DEFAULT_MODEL_ID, label="Model Backbone")
    return demo


def main() -> None:
    """Launch the local Gradio PoC server."""
    demo = build_app()
    demo.launch()


if __name__ == "__main__":
    main()
