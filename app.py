"""Root entrypoint for Hugging Face Spaces (serves FastAPI + Gradio Studio on port 7860)."""

import os
import spaces
import uvicorn


@spaces.GPU
def _zerogpu_warmup():
    return True


if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(
        "api.serve_all:app",
        host="0.0.0.0",
        port=port,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
