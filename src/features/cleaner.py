"""
Tabular Data Cleaning & Single-Listing Inference Preparation.

Replicates the exact tabular cleaning, missing value imputation, outlier filtering,
and apartment living-area rectification logic from `DLEstateProject.ipynb` (Cells 22–36).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config_loader import load_config

# Category-level & bedroom-level medians derived from the verified baseline 942 dataset
DEFAULT_BEDROOMS_BY_CATEGORY: dict[str, float] = {
    "apartment": 4.0,
    "floor": 5.0,
}
DEFAULT_GLOBAL_BEDROOMS: float = 4.0

DEFAULT_APARTMENT_AREA_BY_BEDROOMS: dict[float, float] = {
    1.0: 75.0,
    2.0: 115.0,
    3.0: 140.0,
    4.0: 165.0,
    5.0: 205.0,
    6.0: 240.0,
    7.0: 270.0,
    8.0: 300.0,
}

CATEGORY_NORMALIZATION_MAP: dict[str, str] = {
    "شقة": "apartment",
    "apartment": "apartment",
    "apt": "apartment",
    "دور": "floor",
    "floor": "floor",
    "فيلا": "villa",
    "villa": "villa",
}


def normalize_category(value: Any) -> str:
    """Normalize Arabic/English property category values to training vocabulary."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "apartment"
    raw = str(value).strip().lower()
    return CATEGORY_NORMALIZATION_MAP.get(raw, raw or "apartment")


def clean_listings_dataframe(
    df: pd.DataFrame,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Apply exact notebook tabular cleaning pipeline to a batch listings DataFrame:
      1. Drop unused/high-null raw columns (if present).
      2. Deduplicate by `property_id` (keep='last').
      3. Impute missing `bedrooms` via category-grouped median, then global median fallback.
      4. Filter outliers: `price >= 50000` and `25 <= built_up_area <= 2500`.
      5. Rectify corrupted apartment living areas (`category == 'apartment' & built_up_area > 500`)
         using bedroom-grouped median of normal apartments (`<= 500`), fallback `140.0`.
      6. Apply final upper area cap (`built_up_area <= 800.0`).
      7. Compute `price_per_sqm` and `log_price = np.log1p(price)`.
    """
    config = cfg or load_config()
    cleaning_cfg = config["data_cleaning"]
    dropped_cols = config["features"].get("dropped_raw_columns", [])

    data = df.copy()

    # 1. Drop unused raw columns
    cols_to_drop = [c for c in dropped_cols if c in data.columns]
    if cols_to_drop:
        data.drop(columns=cols_to_drop, inplace=True)

    # 2. Deduplicate by property_id
    if "property_id" in data.columns:
        data = data.drop_duplicates(subset=["property_id"], keep="last").copy()

    # Normalize categorical strings
    if "category" in data.columns:
        data["category"] = data["category"].apply(normalize_category)
    for col in ("city", "district"):
        if col in data.columns:
            data[col] = data[col].fillna("Unspecified").astype(str).str.strip()

    # Coerce numeric columns safely
    for num_col in ("price", "built_up_area", "bedrooms", "property_age", "lat", "lng"):
        if num_col in data.columns:
            data[num_col] = pd.to_numeric(data[num_col], errors="coerce")

    if "property_age" in data.columns:
        data["property_age"] = data["property_age"].fillna(0).clip(lower=0).astype(int)

    # Drop rows missing essential target/geometry/area fields
    essential = [c for c in ("price", "built_up_area", "lat", "lng") if c in data.columns]
    if essential:
        data = data.dropna(subset=essential).copy()

    # 3. Bedroom imputation (exact notebook logic: category median -> global median)
    if "bedrooms" in data.columns:
        if "category" in data.columns and len(data) > 0:
            data["bedrooms"] = data.groupby("category")["bedrooms"].transform(
                lambda grp: grp.fillna(grp.median())
            )
        global_med = data["bedrooms"].median()
        if pd.isna(global_med):
            global_med = DEFAULT_GLOBAL_BEDROOMS
        data["bedrooms"] = data["bedrooms"].fillna(global_med).astype(float)

    # 4. Logic-based outlier filtration
    min_price = float(cleaning_cfg["min_price_sar"])
    raw_min_area = float(cleaning_cfg["raw_min_built_up_area_sqm"])
    raw_max_area = float(cleaning_cfg["raw_max_built_up_area_sqm"])

    if "price" in data.columns:
        data = data[data["price"] >= min_price].copy()

    if "built_up_area" in data.columns:
        data = data[
            (data["built_up_area"] >= raw_min_area)
            & (data["built_up_area"] <= raw_max_area)
        ].copy()

        # 5. Domain-specific correction for corrupted apartment living areas (> 500 sqm)
        corrupted_thresh = float(cleaning_cfg["apartment_corrupted_area_threshold_sqm"])
        fallback_area = float(cleaning_cfg["apartment_area_fallback_sqm"])

        if "category" in data.columns and "bedrooms" in data.columns:
            normal_apts = data[
                (data["category"] == "apartment")
                & (data["built_up_area"] <= corrupted_thresh)
            ]
            median_area_by_bed = (
                normal_apts.groupby("bedrooms")["built_up_area"].median().to_dict()
                if not normal_apts.empty
                else DEFAULT_APARTMENT_AREA_BY_BEDROOMS
            )
            mask_corrupted = (data["category"] == "apartment") & (
                data["built_up_area"] > corrupted_thresh
            )
            if mask_corrupted.any():
                data.loc[mask_corrupted, "built_up_area"] = data.loc[
                    mask_corrupted, "bedrooms"
                ].map(median_area_by_bed)
                data["built_up_area"] = data["built_up_area"].fillna(fallback_area)

        # 6. Final upper living-area cap (<= 800 sqm)
        final_max_area = float(cleaning_cfg["final_max_built_up_area_sqm"])
        data = data[data["built_up_area"] <= final_max_area].copy()

    # 7. Derived EDA & target fields
    if "price" in data.columns and "built_up_area" in data.columns:
        data["price_per_sqm"] = data["price"] / data["built_up_area"]
        data["log_price"] = np.log1p(data["price"])

    data.reset_index(drop=True, inplace=True)
    return data


# Canonical alias used across ingestion and continuous retraining pipelines
clean_tabular_dataframe = clean_listings_dataframe


def _safe_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    try:
        parsed = float(value)
        return default if np.isnan(parsed) or np.isinf(parsed) else parsed
    except (TypeError, ValueError):
        return default


def prepare_single_listing(
    payload: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    rectify_corrupted_apartment_area: bool = True,
) -> pd.DataFrame:
    """
    Sanitize and transform a single real-time inference payload into a 1-row DataFrame
    with the exact feature columns expected by the 5-fold preprocessors.

    Safely handles unseen cities/districts (passed cleanly to `OneHotEncoder(handle_unknown='ignore')`),
    missing bedrooms/age, and computes `price_per_sqm` if `price` is supplied.
    """
    config = cfg or load_config()
    cleaning_cfg = config["data_cleaning"]

    category = normalize_category(payload.get("category", "apartment"))
    city = str(payload.get("city") or "Unspecified").strip() or "Unspecified"
    district = str(payload.get("district") or "Unspecified").strip() or "Unspecified"

    # Bedrooms imputation fallback matching training category medians
    raw_bedrooms = payload.get("bedrooms")
    default_beds = DEFAULT_BEDROOMS_BY_CATEGORY.get(category, DEFAULT_GLOBAL_BEDROOMS)
    bedrooms = _safe_float(raw_bedrooms, default_beds)
    bedrooms = float(np.clip(bedrooms, 1.0, 20.0))

    # Built-up area sanitization + apartment plot-area rectification parity
    built_up_area = _safe_float(payload.get("built_up_area"), 150.0)
    raw_min_area = float(cleaning_cfg["raw_min_built_up_area_sqm"])
    corrupted_thresh = float(cleaning_cfg["apartment_corrupted_area_threshold_sqm"])
    fallback_area = float(cleaning_cfg["apartment_area_fallback_sqm"])
    final_max_area = float(cleaning_cfg["final_max_built_up_area_sqm"])

    if built_up_area < raw_min_area:
        built_up_area = raw_min_area
    if rectify_corrupted_apartment_area and category == "apartment" and built_up_area > corrupted_thresh:
        built_up_area = DEFAULT_APARTMENT_AREA_BY_BEDROOMS.get(round(bedrooms), fallback_area)
    if built_up_area > final_max_area:
        built_up_area = final_max_area

    property_age = int(max(0, round(_safe_float(payload.get("property_age"), 0.0))))

    # Default coordinates to central Riyadh if missing/invalid
    lat = _safe_float(payload.get("lat"), 24.7136)
    lng = _safe_float(payload.get("lng"), 46.6753)

    record: dict[str, Any] = {
        "built_up_area": float(built_up_area),
        "bedrooms": float(bedrooms),
        "property_age": int(property_age),
        "lat": float(lat),
        "lng": float(lng),
        "category": category,
        "city": city,
        "district": district,
    }

    # Optional price & derived price_per_sqm (if provided for auditing/evaluation)
    raw_price = payload.get("price")
    if raw_price is not None and raw_price != "":
        price_val = _safe_float(raw_price, 0.0)
        if price_val > 0:
            record["price"] = float(price_val)
            record["price_per_sqm"] = float(price_val / built_up_area)
            record["log_price"] = float(np.log1p(price_val))

    return pd.DataFrame([record])
