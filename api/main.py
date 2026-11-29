"""
FastAPI Production Inference & Monitoring Service for Saudi-Real-Estate-Multimodal-MLOps.

Endpoints:
  - GET  /health              : Check `saudi_real_estate_db` connectivity, listing counts, and model status.
  - POST /predict             : Single-property multimodal inference + Gemini bilingual report + DB log.
  - POST /predict-batch       : Guardrailed batch CSV/Excel + optional ZIP valuation
                                (500 tabular / 30 image-backed / 25 MB ZIP; compact summary-only DB log).
  - GET  /monitoring/summary  : Baseline (`baseline_942`) vs. new/logged distributions, drift stats,
                                and retraining progress toward the 150-listing threshold.
"""

from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from src.config_loader import REQUIRED_DB_NAME, get_isolated_mongodb, load_config
from src.features.vision_extractor import VisionExtractor
from src.inference.batch_processor import (
    MAX_ZIP_BYTES,
    BatchValidationError,
    load_tabular_file_bytes,
    process_batch_dataframe,
)
from src.inference.predictor import HybridPredictor
from src.llm.advisor import GeminiAdvisor

logger = logging.getLogger(__name__)

# Module-level state populated cleanly on startup / lazy access
_STATE: dict[str, Any] = {
    "cfg": None,
    "vision_extractor": None,
    "predictor": None,
    "advisor": None,
}


def _ensure_initialized() -> dict[str, Any]:
    if _STATE["cfg"] is None:
        _STATE["cfg"] = load_config()
    if _STATE["vision_extractor"] is None:
        _STATE["vision_extractor"] = VisionExtractor(cfg=_STATE["cfg"])
    if _STATE["predictor"] is None:
        _STATE["predictor"] = HybridPredictor(
            cfg=_STATE["cfg"],
            vision_extractor=_STATE["vision_extractor"],
        )
    if _STATE["advisor"] is None:
        _STATE["advisor"] = GeminiAdvisor()
    return _STATE


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_initialized()
    yield


app = FastAPI(
    title="Saudi Real Estate Multimodal Valuation API",
    description=(
        "Production 5-Fold Hybrid Ensemble (LightGBM + Dual-Stream Multimodal NN) "
        "with 3-Stage Vision Auditing (MD5/dHash -> CLIP > 0.52 -> EfficientNetB0), "
        "Guardrailed Batch Valuation, and Gemini 2.5 Flash Bilingual Valuation Advisor."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _compute_distribution_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "std": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "std": round(float(np.std(arr)), 2),
        "min": round(float(np.min(arr)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def _relative_mean_shift_pct(baseline_mean: float | None, current_mean: float | None) -> float | None:
    if baseline_mean is None or current_mean is None or baseline_mean == 0:
        return None
    return round(((current_mean - baseline_mean) / abs(baseline_mean)) * 100.0, 2)


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Verify isolated `saudi_real_estate_db` connectivity, listing counts, and loaded model version."""
    state = _ensure_initialized()
    cfg = state["cfg"]
    predictor: HybridPredictor = state["predictor"]

    db_status = "disconnected"
    total_listings = None
    untrained_listings = None
    prediction_logs_count = None
    db_error = None

    client = None
    try:
        client, db = get_isolated_mongodb(cfg)
        assert db.name == "saudi_real_estate_db"
        db.command("ping")

        listings_col = db[cfg["mongodb"]["listings_collection"]]
        logs_col = db[cfg["mongodb"]["logs_collection"]]

        total_listings = int(listings_col.count_documents({}))
        untrained_listings = int(listings_col.count_documents({"trained": False}))
        prediction_logs_count = int(logs_col.count_documents({}))
        db_status = "connected"
    except Exception as exc:
        db_error = str(exc)
        logger.warning("MongoDB health check failed: %s", exc)
    finally:
        if client is not None:
            client.close()

    return {
        "status": "healthy" if db_status == "connected" else "degraded",
        "database": REQUIRED_DB_NAME,
        "database_status": db_status,
        "database_error": db_error,
        "total_listings": total_listings,
        "untrained_listings": untrained_listings,
        "prediction_logs_count": prediction_logs_count,
        "retrain_threshold": int(cfg["retraining"]["retrain_new_listings_threshold"]),
        "model_version": predictor.model_version,
        "n_folds_loaded": len(predictor.folds),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/predict")
async def predict_property(
    city: str = Form(..., description="Saudi city name (e.g., الرياض, جدة)"),
    district: str = Form(..., description="District/neighborhood name"),
    category: str = Form("apartment", description="Property category: apartment or floor"),
    built_up_area: float = Form(..., gt=0, description="Built-up living area in square meters"),
    bedrooms: float = Form(4.0, ge=1, le=20, description="Number of bedrooms"),
    property_age: int = Form(0, ge=0, le=80, description="Property age in years"),
    lat: float = Form(24.7136, description="Latitude"),
    lng: float = Form(46.6753, description="Longitude"),
    generate_advice: bool = Form(True, description="Whether to generate bilingual Gemini report"),
    images: Optional[List[UploadFile]] = File(default=None),
) -> dict[str, Any]:
    """
    Run full single-property multimodal valuation:
      1. 3-stage VisionExtractor (MD5/dHash dedup -> CLIP > 0.52 -> EfficientNetB0 max 8)
      2. 5-fold HybridPredictor (0.5 LightGBM + 0.5 Multimodal NN)
      3. Gemini 2.5 Flash bilingual valuation report (with rule-based fallback)
      4. Persist prediction event + image audit stats to `saudi_real_estate_db.prediction_logs`
    """
    state = _ensure_initialized()
    cfg = state["cfg"]
    predictor: HybridPredictor = state["predictor"]
    advisor: GeminiAdvisor = state["advisor"]

    payload = {
        "city": city,
        "district": district,
        "category": category,
        "built_up_area": built_up_area,
        "bedrooms": bedrooms,
        "property_age": property_age,
        "lat": lat,
        "lng": lng,
    }

    image_bytes_list: list[bytes] = []
    if images:
        for upload in images[:12]:
            content = await upload.read()
            if content:
                image_bytes_list.append(content)

    try:
        prediction = predictor.predict(payload=payload, images=image_bytes_list)
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    advice_result = (
        advisor.generate_report(prediction["sanitized_features"], prediction)
        if generate_advice
        else {"report_markdown": "", "provider": "disabled", "fallback_reason": None}
    )

    logged_to_db = False
    log_error = None
    timestamp_utc = datetime.now(timezone.utc).isoformat()

    log_doc = {
        "event_type": "single_valuation",
        "timestamp_utc": timestamp_utc,
        "input_features": prediction["sanitized_features"],
        "predicted_price_sar": prediction["predicted_price_sar"],
        "lgbm_price_sar": prediction["lgbm_price_sar"],
        "nn_price_sar": prediction["nn_price_sar"],
        "confidence_low_sar": prediction["confidence_low_sar"],
        "confidence_high_sar": prediction["confidence_high_sar"],
        "price_per_sqm": prediction["price_per_sqm"],
        "model_version": prediction["model_version"],
        "image_audit_summary": prediction["image_audit_summary"],
        "advisor_provider": advice_result["provider"],
    }

    client = None
    try:
        client, db = get_isolated_mongodb(cfg)
        assert db.name == "saudi_real_estate_db"
        logs_col = db[cfg["mongodb"]["logs_collection"]]
        logs_col.insert_one(log_doc.copy())
        logged_to_db = True
    except Exception as exc:
        log_error = str(exc)
        logger.warning("Failed to log prediction to saudi_real_estate_db.prediction_logs: %s", exc)
    finally:
        if client is not None:
            client.close()

    return {
        "timestamp_utc": timestamp_utc,
        "predicted_price_sar": prediction["predicted_price_sar"],
        "lgbm_price_sar": prediction["lgbm_price_sar"],
        "nn_price_sar": prediction["nn_price_sar"],
        "confidence_low_sar": prediction["confidence_low_sar"],
        "confidence_high_sar": prediction["confidence_high_sar"],
        "confidence_margin_pct": prediction["confidence_margin_pct"],
        "price_per_sqm": prediction["price_per_sqm"],
        "model_version": prediction["model_version"],
        "sanitized_features": prediction["sanitized_features"],
        "image_audit_summary": prediction["image_audit_summary"],
        "advisor_report": advice_result["report_markdown"],
        "advisor_provider": advice_result["provider"],
        "logged_to_db": logged_to_db,
        "log_error": log_error,
    }


@app.post("/predict-batch")
async def predict_batch(
    file: UploadFile = File(..., description="CSV or Excel (.xlsx) batch property file"),
    images_zip: Optional[UploadFile] = File(
        default=None, description="Optional ZIP archive of property photos (max 25 MB)"
    ),
    output_format: str = Form("json", description="Response format: json, csv, or xlsx"),
):
    """
    Guardrailed batch multimodal valuation:
      - Max 500 properties (tabular-only)
      - Max 30 image-backed properties (via `.zip` `image_files` or `image_urls`)
      - Max 25 MB `.zip` archive size
      - Logs ONLY a compact statistical summary (`event_type: "batch_valuation"`) to
        `saudi_real_estate_db.prediction_logs` (NEVER stores files, ZIPs, images, or batch rows).
    """
    state = _ensure_initialized()
    predictor: HybridPredictor = state["predictor"]

    tabular_bytes = await file.read()
    zip_bytes: bytes | None = None
    if images_zip is not None:
        # Read at most MAX_ZIP_BYTES + 1 bytes so oversized ZIPs are rejected without buffering huge payloads
        zip_bytes = await images_zip.read(MAX_ZIP_BYTES + 1)
        if not zip_bytes:
            zip_bytes = None
        elif len(zip_bytes) > MAX_ZIP_BYTES:
            raise HTTPException(
                status_code=400,
                detail="ZIP archive exceeds the strict 25 MB maximum size limit.",
            )

    try:
        df = load_tabular_file_bytes(tabular_bytes, file.filename or "batch.csv")
        result_df, summary = process_batch_dataframe(
            df=df,
            predictor=predictor,
            zip_source=zip_bytes,
            origin="fastapi_batch",
            log_to_db=True,
        )
    except BatchValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail=f"Batch inference error: {exc}") from exc

    fmt = output_format.strip().lower()
    if fmt == "csv":
        buf = io.StringIO()
        result_df.to_csv(buf, index=False)
        return StreamingResponse(
            iter([buf.getvalue().encode("utf-8-sig")]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=batch_valuations.csv"},
        )
    if fmt == "xlsx":
        buf = io.BytesIO()
        result_df.to_excel(buf, index=False, engine="openpyxl")
        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": "attachment; filename=batch_valuations.xlsx"},
        )

    return {
        "summary": summary,
        "results": result_df.replace({np.nan: None}).to_dict(orient="records"),
    }


@app.get("/monitoring/summary")
def monitoring_summary() -> dict[str, Any]:
    """
    Return baseline (`source: 'baseline_942'`) vs. new/logged feature & price distributions,
    drift indicators, and continuous retraining progress toward the 150-listing threshold.
    """
    state = _ensure_initialized()
    cfg = state["cfg"]
    retrain_threshold = int(cfg["retraining"]["retrain_new_listings_threshold"])

    client = None
    try:
        client, db = get_isolated_mongodb(cfg)
        assert db.name == "saudi_real_estate_db"

        listings_col = db[cfg["mongodb"]["listings_collection"]]
        logs_col = db[cfg["mongodb"]["logs_collection"]]

        projection = {
            "_id": 0,
            "price": 1,
            "built_up_area": 1,
            "bedrooms": 1,
            "price_per_sqm": 1,
            "city": 1,
            "category": 1,
            "source": 1,
            "trained": 1,
        }

        baseline_docs = list(listings_col.find({"source": "baseline_942"}, projection))
        new_docs = list(listings_col.find({"source": {"$ne": "baseline_942"}}, projection))
        untrained_count = int(listings_col.count_documents({"trained": False}))

        log_docs = list(
            logs_col.find(
                {},
                {
                    "_id": 0,
                    "event_type": 1,
                    "predicted_price_sar": 1,
                    "price_per_sqm": 1,
                    "input_features": 1,
                    "image_audit_summary": 1,
                },
            )
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to query {REQUIRED_DB_NAME}: {exc}",
        ) from exc
    finally:
        if client is not None:
            client.close()

    base_area = _compute_distribution_stats(
        [float(d["built_up_area"]) for d in baseline_docs if d.get("built_up_area") is not None]
    )
    base_beds = _compute_distribution_stats(
        [float(d["bedrooms"]) for d in baseline_docs if d.get("bedrooms") is not None]
    )
    base_price = _compute_distribution_stats(
        [float(d["price"]) for d in baseline_docs if d.get("price") is not None]
    )

    new_area = _compute_distribution_stats(
        [float(d["built_up_area"]) for d in new_docs if d.get("built_up_area") is not None]
    )
    new_beds = _compute_distribution_stats(
        [float(d["bedrooms"]) for d in new_docs if d.get("bedrooms") is not None]
    )
    new_price = _compute_distribution_stats(
        [float(d["price"]) for d in new_docs if d.get("price") is not None]
    )

    single_logs = [d for d in log_docs if d.get("event_type") != "batch_valuation"]
    batch_logs_count = len(log_docs) - len(single_logs)

    log_area = _compute_distribution_stats(
        [
            float(d["input_features"]["built_up_area"])
            for d in single_logs
            if d.get("input_features", {}).get("built_up_area") is not None
        ]
    )
    log_beds = _compute_distribution_stats(
        [
            float(d["input_features"]["bedrooms"])
            for d in single_logs
            if d.get("input_features", {}).get("bedrooms") is not None
        ]
    )
    log_price = _compute_distribution_stats(
        [
            float(d["predicted_price_sar"])
            for d in single_logs
            if d.get("predicted_price_sar") is not None
        ]
    )

    comparison_source = "new_listings" if new_docs else "prediction_logs"
    cmp_area = new_area if new_docs else log_area
    cmp_beds = new_beds if new_docs else log_beds
    cmp_price = new_price if new_docs else log_price

    return {
        "database": REQUIRED_DB_NAME,
        "baseline_count": len(baseline_docs),
        "new_listings_count": len(new_docs),
        "prediction_logs_count": len(log_docs),
        "batch_events_count": batch_logs_count,
        "retraining": {
            "untrained_listings": untrained_count,
            "threshold": retrain_threshold,
            "progress_pct": round(
                min(100.0, (untrained_count / max(retrain_threshold, 1)) * 100.0), 2
            ),
            "retrain_ready": untrained_count >= retrain_threshold,
        },
        "distributions": {
            "baseline_942": {
                "built_up_area": base_area,
                "bedrooms": base_beds,
                "price_sar": base_price,
            },
            "new_listings": {
                "built_up_area": new_area,
                "bedrooms": new_beds,
                "price_sar": new_price,
            },
            "prediction_logs": {
                "built_up_area": log_area,
                "bedrooms": log_beds,
                "predicted_price_sar": log_price,
            },
        },
        "drift_metrics": {
            "compared_against": comparison_source,
            "area_mean_shift_pct": _relative_mean_shift_pct(base_area["mean"], cmp_area["mean"]),
            "bedrooms_mean_shift_pct": _relative_mean_shift_pct(
                base_beds["mean"], cmp_beds["mean"]
            ),
            "price_mean_shift_pct": _relative_mean_shift_pct(
                base_price["mean"], cmp_price["mean"]
            ),
        },
        "quality_gate": cfg["retraining"]["quality_gate"],
        "baseline_metrics": cfg["mlflow"]["baseline_metrics"],
    }
