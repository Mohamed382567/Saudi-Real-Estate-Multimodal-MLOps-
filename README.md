---
title: Saudi Real Estate Multimodal MLOps
emoji: 🏢
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
---

# Saudi Real Estate Multimodal Valuation & MLOps Platform

An end-to-end production **Multimodal AI & MLOps** platform engineered to estimate fair market valuations (SAR) for Saudi residential **apartments (`شقة`) and floors (`دور`)**. The system fuses tabular and geospatial property attributes with real interior and exterior architectural photography, backed by automated visual hygiene auditing, a 5-fold hybrid ensemble, continuous retraining with quality gates, and a bilingual RAG-powered Market Copilot.

### Live Production Ecosystem
- **Interactive 3-Tab Gradio Studio (Hugging Face Spaces):** [Saudi Real Estate Multimodal MLOps](https://huggingface.co/spaces/mohamedelbaz-2010/Saudi-Real-Estate-Multimodal-MLOps)
- **Interactive REST API & Swagger Docs:** [FastAPI `/docs`](https://mohamedelbaz-2010-saudi-real-estate-multimodal-mlops.hf.space/docs)
- **Model Registry & Experiment Tracking (DagsHub MLflow):** [Mohamed382567/Saudi-Real-Estate-Multimodal-MLOps](https://dagshub.com/Mohamed382567/Saudi-Real-Estate-Multimodal-MLOps)
- **Source Code & CI/CD Workflows (GitHub):** [Mohamed382567/Saudi-Real-Estate-Multimodal-MLOps](https://github.com/Mohamed382567/Saudi-Real-Estate-Multimodal-MLOps)

---

## End-to-End System Architecture

```mermaid
flowchart LR
    A[Wasalt RapidAPI<br/>5-Key Rotator] --> B[Gentle Weekly Scraper<br/>max 2 pages / 60 listings]
    B --> C[Tabular Cleaner<br/>Parity & Outlier Rules]
    B --> D[3-Stage Vision Pipeline<br/>MD5/dHash -> CLIP >= 0.54 -> EfficientNetB0]
    C & D --> E[(MongoDB Atlas<br/>saudi_real_estate_db)]
    E -->|>= 300 untrained| F[5-Fold Hybrid Retraining<br/>50% LightGBM + 50% Dual-Stream NN]
    F --> G{Quality Gate<br/>R² >= 0.63 & MdAPE <= 10.5%}
    G -->|PASS| H[DagsHub MLflow<br/>Model Registry v1.x]
    G -->|FAIL| X[Abort Promotion<br/>Keep Prod Unchanged]
    H --> I[Hugging Face Spaces ZeroGPU<br/>FastAPI + 3-Tab Gradio Studio]
    E --> I
    E --> J[Streamlit MLOps<br/>Drift & Retrain Monitor]
    H --> J
```

---

## Core Engineering & AI Pillars

### 1. 5-Fold Hybrid Multimodal Ensemble (`src/inference/predictor.py`, `src/training/retrain.py`)
Rather than relying on a single paradigm, the valuation engine blends gradient-boosted decision trees with a late-fusion deep neural network across **5 stratified out-of-fold models**:
- **50% Gradient Boosted Trees (`LGBMRegressor`):** Optimized with Huber loss (`alpha=0.5`), 350 trees, `learning_rate=0.03`, and `num_leaves=15` on 5 numerical features (`built_up_area`, `bedrooms`, `property_age`, `lat`, `lng`) and 3 categorical features (`category`, `city`, `district`). Preprocessing (`RobustScaler` + `OneHotEncoder(handle_unknown='ignore')`) is fitted strictly inside each fold to eliminate data leakage.
- **50% Dual-Stream Multimodal Neural Network (Keras Functional API):**
  - **Tabular Branch:** Processes scaled numerical and encoded categorical vectors (`Dense(64) -> BatchNorm -> Dropout(0.3) -> Dense(32)`).
  - **Visual Branch:** Processes the `1280`-dimensional property photo embedding (`Dense(64) -> BatchNorm -> Dropout(0.3) -> Dense(32)`).
  - **Late Fusion Head:** Concatenates both latent representations (`Dense(32) -> Dropout(0.2) -> Linear(1)`) trained on `log1p(price)` with Huber loss (`delta=0.5`) and inverted via `expm1`.
- **Graceful Multimodal Fallback:** When a property has no valid photos (`valid_images_used = 0`), the visual branch receives a zero-vector embedding so the ensemble seamlessly operates in **Tabular-Only** mode without service degradation.
- **Direct Eager Tensor Inference:** Executes direct forward passes (`nn_model([x_tab, x_vis], training=False)`) across all 5 folds (~40 ms warm latency with zero graph retracing overhead).

| Evaluation Metric (5-Fold OOF on 942 Verified Listings) | Baseline Score | Role in Production |
| :--- | :---: | :--- |
| **OOF $R^2$ (Coefficient of Determination)** | **`0.6551`** | Primary explanatory power benchmark (`>= 0.63` promotion gate) |
| **OOF MdAPE (Median Absolute Percentage Error)** | **`9.21%`** | Drives the dynamic **`±9.21%`** fair-value confidence interval |
| **OOF MAE (Mean Absolute Error)** | **`122,904 SAR`** | Tracks absolute SAR deviation across mid-to-high-tier properties |
| **OOF MAPE (Mean Absolute Percentage Error)** | **`13.42%`** | Monitors tail error sensitivity across luxury properties |

---

### 2. Accelerated 3-Stage Vision Auditing Pipeline (`src/features/vision_extractor.py`)
Real-world Saudi real estate listings frequently contain duplicate uploads, promotional flyers, QR codes, or non-photographic graphics. Every incoming image batch passes through a deterministic 3-stage pipeline:
1. **Stage A — Resize & Dual-Layer Deduplication:**
  - Resizes images to a maximum dimension of `512px` upon ingestion to keep memory footprint bounded.
  - Eliminates exact byte-level duplicates via **MD5** hashing and near-identical crops/re-compressions via 64-bit perceptual **dHash**.
2. **Stage B — Vectorized Binary Zero-Shot CLIP Filtering (`openai/clip-vit-base-patch32`):**
  - Runs a single batched `torch.no_grad()` pass comparing each image against architectural interior/exterior prompts versus non-photographic noise (2D floor plans, 3D CGI renders, marketing banners).
  - **Decoupled Operational Thresholds:**
    - **Unattended Ingestion (`0.54`):** Enforces strict visual purity during weekly scraping so training weights are never polluted by non-photographic assets.
    - **Live User Inference (`0.48`):** Provides a balanced threshold during user valuations to prevent frustrating false rejections of genuine user photos captured under varied indoor lighting.
3. **Stage C — Vectorized `EfficientNetB0` Feature Extraction:**
  - Passes up to `8` audited photos per property through a frozen `EfficientNetB0` backbone (`include_top=False, pooling='avg'`) in a single batched forward pass, mean-pooling the outputs into a compact `1280`-dim `float32` visual signature.

---

### 3. Bilingual Gemini Valuation Advisor & Streaming AI Copilot (`src/llm/`)
- **Executive Bilingual Valuation Report (Tab 1):**
  - Automatically synthesizes quantitative model outputs (`LightGBM`, `Multimodal NN`, `±9.21%` confidence bounds, price per $m^2$, and image audit summary) into structured **English** and RTL-formatted **Arabic** (`<div dir="rtl">`) advisory reports.
  - Translates property categories naturally (`شقة` / `دور`), surfaces regional data-density transparency notes for lower-sample cities, and implements a resilient Gemini Flash failover chain with a `12s` timeout and deterministic fallback templates.
- **Structured-RAG AI Market Copilot (Tab 3):**
  - Streams real-time token responses grounded in a 5-minute cached statistical summary of `saudi_real_estate_db.listings`.
  - Maintains a **10-turn sliding conversation memory** and links directly to the user's most recent valuation from Tab 1 via `gr.State`, enabling follow-up questions like *"Is this price per square meter competitive for Al Narjis?"*.
  - Enforces strict zero-hallucination boundaries (answering only for supported Saudi cities and apartments/floors) and progressive disclosure (clear market language by default, deeper MLOps architecture details when asked).

---

### 4. Guardrailed Batch Valuation Engine (`src/inference/batch_processor.py`, Tab 2)
Designed for real estate analysts, developers, and appraisers evaluating portfolios via CSV or Excel (`.xlsx`):
- **Multi-Source Visual Binding:** Supports local property photo archives uploaded as a `.zip` file (matched via `image_files`) alongside direct external image links (`image_urls`), applying full MD5/dHash deduplication and CLIP auditing per property row.
- **Production Resource Guardrails:** Enforces hard limits of **500 properties** per tabular-only batch, **30 image-backed properties** per multimodal batch, and **25 MB** max `.zip` archive size with explicit per-row garbage collection (`gc.collect()`).
- **Privacy-Preserving Telemetry:** Logs only an aggregated statistical summary (`event_type: "batch_valuation"`) to MongoDB — raw spreadsheets, ZIP archives, and individual client rows are never persisted in the database.

---

### 5. Automated Weekly Ingestion & Gated Continuous Retraining (`src/ingestion/`, `src/training/`)
- **Gentle Scheduled Scraping (`continuous_pipeline.yml`):** Runs weekly via GitHub Actions (`--max-pages 2 --max-listings 60 --delay 1.5`) using a 5-key RapidAPI rotator, 4-stage bedroom extraction, non-residential category filtering, and CLIP `>= 0.54` auditing before upserting new records (`trained: False`) into MongoDB Atlas.
- **Threshold-Driven Retraining & Quality Gate:** Automatically triggers 5-fold retraining once **300 cumulative untrained listings** accumulate. Newly trained models are promoted and registered as a new version (`v1.1`, `v1.2`, ...) in **DagsHub MLflow** **only** if both validation gates pass:
  - `OOF R² >= 0.63` **AND** `OOF MdAPE <= 10.5%`
  - If either metric regresses, promotion is aborted and the existing production model remains untouched.

---

## REST API Endpoints (`api/main.py` & `api/serve_all.py`)

Both the interactive Gradio Studio and the FastAPI REST service run inside a unified ASGI container on port `7860` with Pydantic v2 schema sanitization for seamless proxy compatibility:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | 3-Tab Bilingual Gradio Valuation Studio (`Single Valuation`, `Batch CSV`, `AI Copilot`) |
| `GET` | `/health` | Service health check, loaded fold count (`5`), and MongoDB connection status |
| `POST` | `/predict` | Single-property multimodal valuation (`multipart/form-data` with property fields + optional `images`) |
| `POST` | `/predict-batch` | Guardrailed CSV/Excel + optional `.zip` image archive batch valuation returning scored `.csv`/`.xlsx` |
| `GET` | `/monitoring/summary` | Live model registry version, untrained listing buffer count, and recent prediction telemetry |
| `GET` | `/docs` | Interactive OpenAPI / Swagger UI documentation |

---

## Repository Structure

```text
├── app.py                           # Hugging Face Spaces ZeroGPU + Uvicorn reverse-proxy entrypoint
├── DLRealEstateNotebook.ipynb      # End-to-end EDA, CLIP auditing, feature engineering & model experiments
├── configs/config.yaml              # Centralized features, CLIP thresholds, guardrails & DB/MLflow config
├── src/
│   ├── config_loader.py             # Environment loader & isolated saudi_real_estate_db connector
│   ├── ingestion/scraper.py         # Gentle throttled Wasalt RapidAPI scraper + 5-key rotator
│   ├── features/cleaner.py          # Tabular cleaning parity & single-listing sanitizer
│   ├── features/vision_extractor.py # 3-stage batched MD5/dHash -> CLIP (0.54/0.48) -> EfficientNetB0
│   ├── training/retrain.py          # 5-fold continuous retraining + Quality Gate + MLflow promotion
│   ├── inference/predictor.py       # 5-fold HybridPredictor (local bundle + MLflow fallback)
│   ├── inference/batch_processor.py # Guardrailed CSV/Excel + ZIP/URL multimodal batch engine
│   └── llm/
│       ├── advisor.py               # Automatic bilingual RTL valuation report generator
│       └── copilot.py               # Streaming Structured-RAG Market Copilot
├── api/
│   ├── main.py                      # FastAPI backend endpoints
│   └── serve_all.py                 # Combined ASGI entrypoint mounting Gradio onto FastAPI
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
