"""
Guardrailed Batch Multimodal Valuation Processor.

Shared by BOTH FastAPI (`POST /predict-batch`) and Gradio UI (Tab 2) to guarantee 100% parity:
  - Tabular-Only Batch cap: 500 properties per file
  - Multimodal (image-backed) Batch cap: 30 image-backed properties per batch
  - Optional ZIP Archive size cap: 25 MB max
  - Memory-safe sequential processing: reads only per-row image bytes from ZIP/URLs,
    runs 3-stage VisionExtractor (MD5/dHash -> CLIP > 0.52 -> EfficientNetB0 max 8),
    and immediately releases RAM via `gc.collect()` (512 MB free-tier safe).
  - CRITICAL STORAGE RULE: NEVER writes uploaded spreadsheets, ZIP archives, images,
    or individual batch rows to MongoDB. Logs ONLY a compact statistical summary
    (`event_type: "batch_valuation"`) into `saudi_real_estate_db.prediction_logs`.
"""

from __future__ import annotations

import gc
import io
import logging
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config_loader import get_isolated_mongodb, load_config
from src.inference.predictor import HybridPredictor

logger = logging.getLogger(__name__)

# Hard resource guardrails (512 MB free-tier safe)
MAX_TABULAR_ROWS = 500
MAX_MULTIMODAL_ROWS = 30
MAX_ZIP_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_RAW_IMAGES_PER_ROW = 12
IMAGE_DOWNLOAD_TIMEOUT_SEC = 8
MAX_SINGLE_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB per remote image

CITY_DEFAULT_COORDS: dict[str, tuple[float, float]] = {
    "الرياض": (24.7136, 46.6753),
    "جدة": (21.5433, 39.1728),
    "الخبر": (26.2172, 50.1971),
    "الدمام": (26.4207, 50.0888),
    "مكة المكرمة": (21.3891, 39.8579),
    "المدينة المنورة": (24.5247, 39.5692),
    "جازان": (16.8892, 42.5511),
    "الطائف": (21.2703, 40.4158),
    "بريدة": (26.3260, 43.9750),
    "الظهران": (26.2361, 50.0393),
}

TEMPLATE_COLUMNS: list[str] = [
    "city",
    "district",
    "category",
    "built_up_area",
    "bedrooms",
    "property_age",
    "lat",
    "lng",
    "image_files",
    "image_urls",
]


class BatchValidationError(ValueError):
    """Raised when a batch upload violates hard server-side guardrails or schema rules."""


def generate_sample_template_df() -> pd.DataFrame:
    """Return a clean 4-row sample DataFrame demonstrating both tabular-only and image-backed columns."""
    return pd.DataFrame(
        [
            {
                "city": "الرياض",
                "district": "النرجس",
                "category": "apartment",
                "built_up_area": 165.0,
                "bedrooms": 4,
                "property_age": 0,
                "lat": 24.8306,
                "lng": 46.6380,
                "image_files": "",
                "image_urls": "",
            },
            {
                "city": "جدة",
                "district": "السلامة",
                "category": "apartment",
                "built_up_area": 145.0,
                "bedrooms": 4,
                "property_age": 2,
                "lat": 21.5928,
                "lng": 39.1577,
                "image_files": "",
                "image_urls": "",
            },
            {
                "city": "الرياض",
                "district": "الملقا",
                "category": "floor",
                "built_up_area": 240.0,
                "bedrooms": 5,
                "property_age": 1,
                "lat": 24.8050,
                "lng": 46.6050,
                "image_files": "",
                "image_urls": "",
            },
            {
                "city": "الخبر",
                "district": "الحمراء",
                "category": "apartment",
                "built_up_area": 180.0,
                "bedrooms": 3,
                "property_age": 0,
                "lat": 26.2172,
                "lng": 50.1971,
                "image_files": "",
                "image_urls": "",
            },
        ],
        columns=TEMPLATE_COLUMNS,
    )


def _split_multi_value_cell(value: Any) -> list[str]:
    """Parse comma-, semicolon-, or pipe-separated filenames/URLs from a spreadsheet cell."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []
    parts = [p.strip() for p in re.split(r"[,;|]+", text) if p.strip()]
    return parts[:MAX_RAW_IMAGES_PER_ROW]


def load_tabular_file_bytes(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Read an uploaded CSV or Excel (.xlsx/.xls) file from bytes."""
    lower_name = (filename or "").lower()
    if not file_bytes:
        raise BatchValidationError("Uploaded tabular file is empty. | الملف المرفوع فارغ.")

    try:
        if lower_name.endswith(".csv"):
            return pd.read_csv(io.BytesIO(file_bytes))
        if lower_name.endswith((".xlsx", ".xls")):
            return pd.read_excel(io.BytesIO(file_bytes))
    except Exception as exc:
        raise BatchValidationError(
            f"Could not parse '{filename}'. Please upload a valid UTF-8 CSV or Excel (.xlsx) file. ({exc})"
        ) from exc

    raise BatchValidationError(
        "Unsupported file format. Only `.csv` and `.xlsx` files are accepted. | "
        "صيغة الملف غير مدعومة؛ يُسمح فقط بملفات CSV أو Excel (.xlsx)."
    )


def validate_batch_inputs(
    df: pd.DataFrame,
    zip_size_bytes: int | None = None,
) -> dict[str, int]:
    """
    Enforce hard server-side guardrails before processing:
      - Non-empty DataFrame with required core columns (`city`, `district`, `built_up_area`)
      - Total rows <= 500
      - Image-backed rows <= 30
      - Optional ZIP size <= 25 MB
    """
    if df is None or df.empty:
        raise BatchValidationError(
            "Uploaded file contains 0 property rows. | الملف المرفوع لا يحتوي على أي عقارات."
        )

    # Normalize column headers (strip whitespace)
    col_set = {str(c).strip() for c in df.columns}
    required_cols = {"city", "district", "built_up_area"}
    missing = sorted(required_cols - col_set)
    if missing:
        raise BatchValidationError(
            f"Missing required column(s): {', '.join(missing)}. "
            "Download the sample CSV template for the exact schema."
        )

    if zip_size_bytes is not None and zip_size_bytes > MAX_ZIP_BYTES:
        mb = zip_size_bytes / (1024 * 1024)
        raise BatchValidationError(
            f"ZIP archive size ({mb:.2f} MB) exceeds the strict 25 MB maximum limit. | "
            f"حجم ملف الصور المضغوط ({mb:.2f} ميجابايت) يتجاوز الحد الأقصى المسموح به (25 ميجابايت)."
        )

    total_rows = len(df)
    if total_rows > MAX_TABULAR_ROWS:
        raise BatchValidationError(
            f"Batch file has {total_rows} properties, exceeding the hard limit of {MAX_TABULAR_ROWS} properties per batch. | "
            f"يحتوي الملف على {total_rows} عقاراً، وهو يتجاوز الحد الأقصى ({MAX_TABULAR_ROWS} عقار في الدفعة الواحدة)."
        )

    has_image_files_col = "image_files" in df.columns
    has_image_urls_col = "image_urls" in df.columns

    image_backed_rows = 0
    rows_needing_zip = 0
    for _, row in df.iterrows():
        files = _split_multi_value_cell(row["image_files"]) if has_image_files_col else []
        urls = _split_multi_value_cell(row["image_urls"]) if has_image_urls_col else []
        if files:
            rows_needing_zip += 1
        if files or urls:
            image_backed_rows += 1

    if image_backed_rows > MAX_MULTIMODAL_ROWS:
        raise BatchValidationError(
            f"Batch contains {image_backed_rows} image-backed properties, exceeding the strict cap of "
            f"{MAX_MULTIMODAL_ROWS} multimodal properties per batch (protects 512 MB cloud RAM and prevents timeouts). "
            "Split image-backed listings into batches of ≤ 30, or clear `image_files`/`image_urls` for up to 500 tabular-only rows. | "
            f"يحتوي الملف على {image_backed_rows} عقاراً بصور، والحد الأقصى الصارم هو {MAX_MULTIMODAL_ROWS} عقاراً بصور في الدفعة الواحدة."
        )

    if rows_needing_zip > 0 and not zip_size_bytes:
        raise BatchValidationError(
            f"{rows_needing_zip} row(s) reference `image_files`, but no `.zip` archive was uploaded. "
            "Please attach the corresponding `.zip` file (max 25 MB) or leave `image_files` blank for tabular-only valuation."
        )

    return {
        "total_rows": total_rows,
        "image_backed_rows": image_backed_rows,
        "tabular_only_candidate_rows": total_rows - image_backed_rows,
    }


def _index_zip_members(zf: zipfile.ZipFile) -> dict[str, str]:
    """Map normalized basenames & relative paths inside a ZIP archive to exact ZipInfo filenames."""
    lookup: dict[str, str] = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        rel_norm = info.filename.replace("\\", "/").strip("/").lower()
        if rel_norm.startswith("__macosx/") or "/." in f"/{rel_norm}":
            continue
        base = Path(rel_norm).name.lower()
        lookup[rel_norm] = info.filename
        if base not in lookup:
            lookup[base] = info.filename
    return lookup


def _download_image_url(url: str) -> bytes | None:
    if not url.lower().startswith(("http://", "https://")):
        return None
    try:
        resp = requests.get(
            url,
            timeout=IMAGE_DOWNLOAD_TIMEOUT_SEC,
            headers={"User-Agent": "SaudiRealEstateMLOps/1.0"},
        )
        if resp.status_code == 200 and 1000 <= len(resp.content) <= MAX_SINGLE_IMAGE_BYTES:
            return resp.content
    except Exception as exc:
        logger.debug("Skipping unreachable batch image URL %s (%s)", url, exc)
    return None


def log_batch_summary_to_mongodb(
    summary: dict[str, Any],
    cfg: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """
    CRITICAL STORAGE RULE:
    Log ONLY a compact statistical summary document (`event_type: "batch_valuation"`) into
    `saudi_real_estate_db.prediction_logs`. NEVER store spreadsheets, ZIP archives, images,
    or individual batch rows in MongoDB.
    """
    config = cfg or load_config()
    doc = {
        "event_type": "batch_valuation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "row_count": int(summary["row_count"]),
        "multimodal_rows": int(summary["multimodal_rows"]),
        "tabular_only_rows": int(summary["tabular_only_rows"]),
        "mean_price_sar": float(summary["mean_price_sar"]),
        "median_price_sar": float(summary["median_price_sar"]),
        "min_price_sar": float(summary["min_price_sar"]),
        "max_price_sar": float(summary["max_price_sar"]),
        "mean_price_per_sqm": float(summary["mean_price_per_sqm"]),
        "model_version": str(summary["model_version"]),
        "origin": str(summary.get("origin", "batch")),
    }

    client = None
    try:
        client, db = get_isolated_mongodb(config)
        assert db.name == "saudi_real_estate_db"
        logs_col = db[config["mongodb"]["logs_collection"]]
        logs_col.insert_one(doc)
        return True, None
    except Exception as exc:
        logger.warning("Failed to log batch summary to saudi_real_estate_db.prediction_logs: %s", exc)
        return False, str(exc)
    finally:
        if client is not None:
            client.close()


def process_batch_dataframe(
    df: pd.DataFrame,
    predictor: HybridPredictor,
    zip_source: bytes | Path | str | None = None,
    origin: str = "batch",
    log_to_db: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Validate and score a batch of properties sequentially with strict RAM guardrails.

    Returns:
        result_df: Original columns + `predicted_price_sar`, `confidence_low_sar`,
                   `confidence_high_sar`, `price_per_sqm`, `valid_images_used`, `valuation_mode`
        summary: Compact statistical summary dictionary (safe for KPI cards & MongoDB logging)
    """
    work_df = df.copy()
    work_df.columns = [str(c).strip() for c in work_df.columns]

    zip_size_bytes: int | None = None
    zf: zipfile.ZipFile | None = None
    zip_lookup: dict[str, str] = {}

    if zip_source is not None:
        if isinstance(zip_source, (bytes, bytearray)):
            zip_size_bytes = len(zip_source)
            zip_io: Any = io.BytesIO(zip_source)
        else:
            zip_path = Path(zip_source)
            zip_size_bytes = zip_path.stat().st_size
            zip_io = zip_path

    # Enforce hard validation guardrails BEFORE opening/extracting ZIP
    validate_batch_inputs(work_df, zip_size_bytes=zip_size_bytes)

    if zip_source is not None:
        try:
            zf = zipfile.ZipFile(zip_io, "r")
            zip_lookup = _index_zip_members(zf)
        except zipfile.BadZipFile as exc:
            raise BatchValidationError(
                "Uploaded `.zip` archive is corrupted or invalid. | ملف ZIP المرفوع تالف أو غير صالح."
            ) from exc

    zero_vis = np.zeros(predictor.embedding_dim, dtype=np.float32)

    predicted_prices: list[float] = []
    conf_lows: list[float] = []
    conf_highs: list[float] = []
    prices_per_sqm: list[float] = []
    valid_imgs_counts: list[int] = []
    valuation_modes: list[str] = []

    try:
        for _, row in work_df.iterrows():
            city = str(row.get("city") or "الرياض").strip() or "الرياض"
            default_lat, default_lng = CITY_DEFAULT_COORDS.get(city, (24.7136, 46.6753))

            payload = {
                "city": city,
                "district": str(row.get("district") or "Unspecified").strip() or "Unspecified",
                "category": row.get("category", "apartment"),
                "built_up_area": row.get("built_up_area"),
                "bedrooms": row.get("bedrooms"),
                "property_age": row.get("property_age", 0),
                "lat": row.get("lat") if pd.notna(row.get("lat")) else default_lat,
                "lng": row.get("lng") if pd.notna(row.get("lng")) else default_lng,
            }

            row_file_refs = (
                _split_multi_value_cell(row["image_files"])
                if "image_files" in work_df.columns
                else []
            )
            row_url_refs = (
                _split_multi_value_cell(row["image_urls"])
                if "image_urls" in work_df.columns
                else []
            )

            row_image_bytes: list[bytes] = []
            if zf is not None and row_file_refs:
                for ref in row_file_refs:
                    norm_ref = ref.replace("\\", "/").strip("/").lower()
                    member = zip_lookup.get(norm_ref) or zip_lookup.get(Path(norm_ref).name.lower())
                    if member:
                        try:
                            data = zf.read(member)
                            if data:
                                row_image_bytes.append(data)
                        except Exception:
                            continue

            if row_url_refs:
                remaining_slots = max(0, MAX_RAW_IMAGES_PER_ROW - len(row_image_bytes))
                for url in row_url_refs[:remaining_slots]:
                    downloaded = _download_image_url(url)
                    if downloaded:
                        row_image_bytes.append(downloaded)

            if row_image_bytes:
                # Run full 3-stage VisionExtractor (MD5/dHash -> CLIP > 0.52 -> EfficientNetB0)
                pred = predictor.predict(payload=payload, images=row_image_bytes)
                used_count = int(pred["image_audit_summary"].get("valid_images_used", 0))
                mode = "Multimodal" if used_count > 0 else "Tabular-Only"
                # Release image buffers immediately to keep RAM flat on 512 MB free-tier servers
                del row_image_bytes
                gc.collect()
            else:
                # Fast tabular-only path with explicit (1280,) zero-vector fallback
                pred = predictor.predict(payload=payload, vision_embedding=zero_vis)
                used_count = 0
                mode = "Tabular-Only"

            predicted_prices.append(float(pred["predicted_price_sar"]))
            conf_lows.append(float(pred["confidence_low_sar"]))
            conf_highs.append(float(pred["confidence_high_sar"]))
            prices_per_sqm.append(float(pred["price_per_sqm"]))
            valid_imgs_counts.append(used_count)
            valuation_modes.append(mode)
    finally:
        if zf is not None:
            zf.close()
        gc.collect()

    work_df["predicted_price_sar"] = predicted_prices
    work_df["confidence_low_sar"] = conf_lows
    work_df["confidence_high_sar"] = conf_highs
    work_df["price_per_sqm"] = prices_per_sqm
    work_df["valid_images_used"] = valid_imgs_counts
    work_df["valuation_mode"] = valuation_modes

    multimodal_rows = int(sum(1 for m in valuation_modes if m == "Multimodal"))
    tabular_only_rows = int(len(valuation_modes) - multimodal_rows)

    summary = {
        "event_type": "batch_valuation",
        "row_count": int(len(work_df)),
        "multimodal_rows": multimodal_rows,
        "tabular_only_rows": tabular_only_rows,
        "mean_price_sar": round(float(np.mean(predicted_prices)), 2),
        "median_price_sar": round(float(np.median(predicted_prices)), 2),
        "min_price_sar": round(float(np.min(predicted_prices)), 2),
        "max_price_sar": round(float(np.max(predicted_prices)), 2),
        "mean_price_per_sqm": round(float(np.mean(prices_per_sqm)), 2),
        "model_version": predictor.model_version,
        "origin": origin,
    }

    logged_to_db = False
    log_error = None
    if log_to_db:
        logged_to_db, log_error = log_batch_summary_to_mongodb(summary, cfg=predictor.cfg)

    summary["logged_to_db"] = logged_to_db
    summary["log_error"] = log_error
    return work_df, summary
