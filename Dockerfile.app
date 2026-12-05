FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    TF_CPP_MIN_LOG_LEVEL=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

# Pre-bake CLIP & EfficientNetB0 weights into the Docker image so inference never downloads at runtime
RUN python -c "from transformers import CLIPModel, CLIPProcessor; CLIPModel.from_pretrained('openai/clip-vit-base-patch32'); CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32'); from tensorflow.keras.applications import EfficientNetB0; EfficientNetB0(weights='imagenet', include_top=False, pooling='avg')"

COPY configs/ ./configs/
COPY src/ ./src/
COPY api/ ./api/
COPY ui/ ./ui/

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Serves FastAPI (/health, /predict, /predict-batch, /monitoring/summary, /docs) + Gradio Studio (/) on ${PORT:-7860}
CMD ["sh", "-c", "uvicorn api.serve_all:app --host 0.0.0.0 --port ${PORT:-7860}"]
