"""
Combined Production ASGI Entrypoint (FastAPI + Gradio Studio).

Mounts the 3-Tab Gradio Real Estate Valuation Studio at `/` on top of the FastAPI app
so a single container serves both REST endpoints (`/health`, `/predict`, `/predict-batch`,
`/monitoring/summary`, `/docs`) and the interactive Gradio UI on `${PORT:-7860}`.
"""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import gradio_client.utils as _gc_utils

# Patch gradio_client schema parser for Pydantic v2 boolean schemas (`additionalProperties: True/False`)
_orig_get_type = _gc_utils.get_type
_orig_json_schema_to_python_type = _gc_utils._json_schema_to_python_type


def _safe_get_type(schema):
    if isinstance(schema, bool):
        return "Any"
    return _orig_get_type(schema)


def _safe_json_schema_to_python_type(schema, defs=None):
    if isinstance(schema, bool):
        return "Any"
    return _orig_json_schema_to_python_type(schema, defs)


_gc_utils.get_type = _safe_get_type
_gc_utils._json_schema_to_python_type = _safe_json_schema_to_python_type

from api.main import app as fastapi_app
from ui.app import build_interface

gradio_demo = build_interface()
app = gr.mount_gradio_app(
    fastapi_app,
    gradio_demo,
    path="/",
    ssr_mode=False,
)
