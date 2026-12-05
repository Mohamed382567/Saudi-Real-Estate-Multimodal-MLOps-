---
title: Saudi Real Estate Multimodal MLOps
emoji: 🏢
colorFrom: emerald
colorTo: slate
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
---

# Saudi Real Estate Multimodal Valuation & MLOps Platform

End-to-end production **Multimodal AI & MLOps** platform for estimating fair market valuations (SAR) of Saudi residential **apartments (`شقة`) and floors (`دور`)** by fusing tabular/geospatial property features with real interior & exterior architectural photos.

---

## System Architecture

```mermaid
flowchart LR
    A[Wasalt RapidAPI<br/>5-Key Rotator] --> B[Gentle Weekly Scraper<br/>max 2 pages / 60 listings]
    B --> C[Tabular Cleaner<br/>Parity Rules]
    B --> D[3-Stage Vision Pipeline<br/>MD5/dHash -> CLIP >= 0.54 -> EfficientNetB0]
    C & D --> E[(MongoDB Atlas<br/>saudi_real_estate_db)]
    E -->|>= 300 untrained| F[5-Fold Hybrid Retraining<br/>50% LightGBM + 50% Dual-Stream NN]
    F --> G{Quality Gate<br/>R² >= 0.63 & MdAPE <= 10.5%}
    G -->|PASS| H[DagsHub MLflow<br/>Model Registry v1.x]
    G -->|FAIL| X[Abort Promotion<br/>Keep Prod Unchanged]
    H --> I[FastAPI + 3-Tab Gradio Studio<br/>CLIP >= 0.48 · Batch CSV · Streaming Copilot]
    E --> I
    E --> J[Streamlit MLOps<br/>Drift & Retrain Monitor]
    H --> J
```

### Key Engineering Highlights
1. **5-Fold Hybrid Multimodal Ensemble** (`src/inference/predictor.py`, `src/training/retrain.py`):
   * **50% LightGBM (`LGBMRegressor`)**: Huber loss (`alpha=0.5`), 350 trees, `lr=0.03`, `num_leaves=15` trained on 5 numeric (`built_up_area`, `bedrooms`, `property_age`, `lat`, `lng`) + 3 categorical (`category`, `city`, `district`) features with strictly in-fold `RobustScaler` + `OneHotEncoder(handle_unknown='ignore')`.
   * **50% Dual-Stream Multimodal Neural Network (Keras Functional API)**: Parallel Tabular stream (`64 -> BN -> Drop(0.3) -> 32`) + Vision stream (`1280 -> 64 -> BN -> Drop(0.3) -> 32`) merged via Late Fusion (`32 -> Drop(0.2) -> Linear(1)`), trained on `log1p(price)` with Huber loss (`delta=0.5`) and inverted via `expm1`.
   * **Direct Eager Inference**: Uses direct tensor forward passes (`nn_model([x_tab, x_vis], training=False)`) across all 5 folds (~40 ms warm latency, zero Keras retracing warnings).
   * **Baseline 5-Fold OOF Performance (942 verified listings)**: **OOF R² = `0.6551`**, **OOF MdAPE = `9.21%`** (drives the ±9.21% fair-value confidence band), **OOF MAE = `122,904 SAR`**, **OOF MAPE = `13.42%`**.

2. **Accelerated 3-Stage Vision Auditing with Decoupled CLIP Thresholds** (`src/features/vision_extractor.py`):
   * **Stage A — Resize & Dual-Layer Deduplication**: Resizes incoming images to max `512px` upon load and deduplicates via exact byte-level **MD5** + 64-bit perceptual **dHash**.
   * **Stage B — Vectorized Binary Zero-Shot CLIP (`openai/clip-vit-base-patch32`)**: Single batched `torch.no_grad()` pass rejecting 2D floor plans, 3D CGI renders, and promotional flyers/barcodes using decoupled thresholds:
     * **Unattended Ingestion (`0.54`)**: Stricter purity threshold during weekly scraping to keep training data clean.
     * **Live User Inference (`0.48`)**: More forgiving threshold during interactive valuations to minimize false rejections of genuine user photos under varied lighting.
   * **Stage C — Vectorized EfficientNetB0 Extraction**: Single direct Keras forward pass (`include_top=False, pooling='avg'`, capped at `8` valid photos, mean-pooled into a `1280`-dim `float32` embedding with zero-vector fallback).

3. **Bilingual Gemini Advisor & Scope-Bounded Streaming AI Market Copilot** (`src/llm/advisor.py`, `src/llm/copilot.py`):
   * **Automatic Bilingual Report (Tab 1)**: Generates executive English + RTL-wrapped Arabic (`<div dir="rtl">`) valuation reports with localized Arabic property types (`شقة` / `دور`), clean Unicode `±` formatting, city data-density transparency for lower-sample cities, and a resilient Flash failover chain with `12s` timeout + deterministic fallback.
   * **Standalone & Linked AI Market Copilot (Tab 3)**: Token-streaming **Structured RAG** assistant grounded in a 5-minute cached summary of `saudi_real_estate_db.listings`, featuring 10-turn sliding conversation memory, live linking to Tab 1's most recent valuation (`gr.State`), progressive disclosure (everyday language by default, deep MLOps specs on technical queries), sample-size honesty, and strict zero-hallucination scope boundaries (supported Saudi cities and apartments/floors only).

4. **Guardrailed Batch Valuation** (`src/inference/batch_processor.py`, `POST /predict-batch`, Tab 2):
   * Hard server-side guardrails: **500 properties** max for tabular-only CSV/Excel batches, **30 image-backed properties** max for multimodal batches (`image_files` via `.zip` or direct `image_urls`), and **25 MB** max `.zip` archive size with per-row `gc.collect()` (512 MB free-tier safe).
   * Logs **only** a compact statistical summary (`event_type: "batch_valuation"`) to `saudi_real_estate_db.prediction_logs` — raw files, ZIP archives, and individual batch rows are never stored in MongoDB.

5. **Gentle Automated Ingestion, Continuous Retraining & Quality Gate** (`src/ingestion/scraper.py`, `src/training/retrain.py`):
   * Weekly GitHub Actions schedule (`cron: '0 3 */7 * *'`) scrapes gently (`--max-pages 2 --max-listings 60 --delay 1.5`) with 5-key RapidAPI failover, 4-stage bedroom resolution, `Others` exclusion, CLIP `>= 0.54` filtering, and isolated upserts (`trained: False`, `assert db.name == "saudi_real_estate_db"`).
   * Retraining triggers automatically once **300 cumulative untrained listings** accumulate (or via manual `workflow_dispatch` with `force_retrain=true`) using fixed tuned hyperparameters (no Optuna inside CI/CD).
   * **Quality Gate**: Promotes artifacts and registers a new version (`v1.1`, `v1.2`, ...) in DagsHub MLflow **only** if `OOF R² >= 0.63` AND `OOF MdAPE <= 10.5%`.

---

## Repository Structure

```text
├── configs/config.yaml              # Centralized features, thresholds, guardrails & DB/MLflow config
├── src/
│   ├── config_loader.py             # Env loader & strictly isolated saudi_real_estate_db connector
│   ├── ingestion/scraper.py         # Gentle throttled Wasalt RapidAPI scraper + 5-key rotator
│   ├── features/cleaner.py          # Tabular cleaning parity & single-listing sanitizer
│   ├── features/vision_extractor.py # 3-stage batched MD5/dHash -> CLIP (0.54/0.48) -> EfficientNetB0
│   ├── training/retrain.py          # 5-fold continuous retraining + Quality Gate + MLflow promotion
│   ├── inference/predictor.py       # 5-fold HybridPredictor (local bundle + MLflow fallback)
│   ├── inference/batch_processor.py # Guardrailed CSV/Excel + ZIP/URL batch engine
│   └── llm/
│       ├── advisor.py               # Automatic bilingual RTL valuation report generator
│       └── copilot.py               # Streaming Structured-RAG Market Copilot
├── api/
│   ├── main.py                      # FastAPI service (/health, /predict, /predict-batch, /monitoring/summary)
│   └── serve_all.py                 # Combined ASGI app mounting Gradio Studio onto FastAPI
├── ui/app.py                        # 3-Tab Bilingual Gradio Valuation Studio
├── monitoring/dashboard.py          # Streamlit MLOps Registry, Retraining Gauge & Drift Dashboard
├── scripts/seed_cloud.py            # Baseline 942-listing MongoDB + DagsHub MLflow v1.0 seeder
├── tests/                           # Smoke, API/Copilot, Ingestion & Retraining Gate pytest suites
├── Dockerfile.app                   # Combined FastAPI + Gradio Studio container (${PORT:-7860})
├── Dockerfile.dashboard             # Streamlit MLOps Monitoring container (${PORT:-8501})
└── .github/workflows/
    ├── ci.yml                       # Automated pytest CI on push/PR to main
    └── continuous_pipeline.yml      # Weekly gentle ingestion + gated continuous retraining
```

---

## Quick Start (Python 3.11)

### 1. Install Dependencies & Configure `.env`
```bash
cp .env.example .env
# Populate MONGODB_URI, DAGSHUB_*, GEMINI_API_KEY, and RAPIDAPI_KEY_1..5
pip install -r requirements.txt
```

### 2. Run Locally
```bash
# Option A: Combined FastAPI + 3-Tab Gradio Studio (http://127.0.0.1:7860 & /docs)
uvicorn api.serve_all:app --host 127.0.0.1 --port 7860

# Option B: Standalone Gradio Studio (http://127.0.0.1:7860)
python ui/app.py

# Option C: Standalone FastAPI Backend (http://127.0.0.1:8000/docs)
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload

# Streamlit MLOps Monitoring Dashboard (http://localhost:8501)
streamlit run monitoring/dashboard.py
```

### 3. Run Pipelines & Tests
```bash
# Gentle ingestion dry-run
python -m src.ingestion.scraper --max-pages 1 --max-listings 10 --delay 1.5 --dry-run

# Check continuous retraining threshold (exits 0 cleanly if < 300 untrained)
python -m src.training.retrain

# Run full pytest suite
pytest -v
```

### 4. Docker Deployment
```bash
# Build & run combined FastAPI + Gradio Studio container
docker build -f Dockerfile.app -t saudi-real-estate-app .
docker run --env-file .env -p 7860:7860 saudi-real-estate-app

# Build & run Streamlit Monitoring Dashboard container
docker build -f Dockerfile.dashboard -t saudi-real-estate-dashboard .
docker run --env-file .env -p 8501:8501 saudi-real-estate-dashboard
```

### 5. Required GitHub Actions Secrets
Configure these secrets in **Settings → Secrets and variables → Actions** for `continuous_pipeline.yml`:
* `MONGODB_URI`
* `DAGSHUB_USERNAME`
* `DAGSHUB_TOKEN`
* `GEMINI_API_KEY`
* `RAPIDAPI_KEY_1` … `RAPIDAPI_KEY_5`
