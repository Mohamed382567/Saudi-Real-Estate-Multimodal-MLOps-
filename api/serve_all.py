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
import gradio.blocks as _gr_blocks
import gradio_client.utils as _gc_utils


def _sanitize_schema(obj):
    if isinstance(obj, bool):
        return {"type": "string"}
    if isinstance(obj, dict):
        return {
            k: ({"type": "string"} if k == "additionalProperties" and isinstance(v, bool) else _sanitize_schema(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_sanitize_schema(item) for item in obj]
    return obj


_orig_json_schema_to_python_type = _gc_utils.json_schema_to_python_type


def _safe_json_schema_to_python_type(schema):
    try:
        return _orig_json_schema_to_python_type(_sanitize_schema(schema))
    except Exception:
        return "Any"


_gc_utils.json_schema_to_python_type = _safe_json_schema_to_python_type
_gr_blocks.client_utils.json_schema_to_python_type = _safe_json_schema_to_python_type

from api.main import app as fastapi_app
from ui.app import build_interface

gradio_demo = build_interface()
app = gr.mount_gradio_app(
    fastapi_app,
    gradio_demo,
    path="/",
    ssr_mode=False,
)
