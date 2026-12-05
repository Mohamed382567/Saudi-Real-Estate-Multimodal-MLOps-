"""
Combined Production ASGI Entrypoint (FastAPI + Gradio Studio).

Mounts the 3-Tab Gradio Real Estate Valuation Studio at `/` on top of the FastAPI app
so a single Docker container (`Dockerfile.app`) serves both REST endpoints
(`/health`, `/predict`, `/predict-batch`, `/monitoring/summary`, `/docs`)
and the interactive Gradio UI on `${PORT:-7860}`.
"""

from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from api.main import app as fastapi_app
from ui.app import build_interface

root_app = FastAPI()
root_app.mount("/api", fastapi_app)


@root_app.get("/health")
def root_health():
    from api.main import health_check
    return health_check()

gradio_demo = build_interface()
app = gr.mount_gradio_app(
    fastapi_app,
    gradio_demo,
    path="/",
)
