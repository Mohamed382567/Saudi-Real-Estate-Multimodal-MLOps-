"""
Live MLOps Monitoring & Drift Dashboard (Streamlit).

Strictly connected to the isolated `saudi_real_estate_db` database and DagsHub MLflow:
  (a) Model Registry version & baseline 5-fold OOF metrics (R² = 0.6551, MdAPE = 9.21%)
  (b) Continuous Training Progress Gauge (untrained listings / 150 threshold)
  (c) Data Drift & Distribution Analytics (Price/sqm by city, area distributions,
      and live `prediction_logs` with image audit statistics)

Run:
    streamlit run monitoring/dashboard.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path when launched via `streamlit run monitoring/dashboard.py`
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config_loader import REQUIRED_DB_NAME, get_isolated_mongodb, load_config, load_env

st.set_page_config(
    page_title="Saudi Real Estate MLOps Monitor",
    page_icon="🏙️",
    layout="wide",
)


@st.cache_data(ttl=60)
def fetch_mongodb_data() -> tuple[pd.DataFrame, pd.DataFrame, int, str | None]:
    cfg = load_config()
    client = None
    try:
        client, db = get_isolated_mongodb(cfg)
        assert db.name == "saudi_real_estate_db"

        listings_col = db[cfg["mongodb"]["listings_collection"]]
        logs_col = db[cfg["mongodb"]["logs_collection"]]

        listing_docs = list(
            listings_col.find(
                {},
                {
                    "_id": 0,
                    "property_id": 1,
                    "price": 1,
                    "built_up_area": 1,
                    "price_per_sqm": 1,
                    "category": 1,
                    "bedrooms": 1,
                    "city": 1,
                    "district": 1,
                    "property_age": 1,
                    "image_count": 1,
                    "source": 1,
                    "trained": 1,
                },
            )
        )
        untrained_count = int(listings_col.count_documents({"trained": False}))
        log_docs = list(logs_col.find({}, {"_id": 0}).sort("timestamp_utc", -1).limit(500))

        return pd.DataFrame(listing_docs), pd.DataFrame(log_docs), untrained_count, None
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(), 0, str(exc)
    finally:
        if client is not None:
            client.close()


@st.cache_data(ttl=120)
def fetch_mlflow_registry_status() -> dict[str, Any]:
    cfg = load_config()
    load_env()
    fallback = {
        "connected": False,
        "model_name": cfg["mlflow"]["registered_model_name"],
        "version": cfg["mlflow"]["baseline_version_label"],
        "oof_r2": cfg["mlflow"]["baseline_metrics"]["oof_r2"],
        "oof_mdape": cfg["mlflow"]["baseline_metrics"]["oof_mdape"],
        "oof_mae_sar": cfg["mlflow"]["baseline_metrics"]["oof_mae_sar"],
        "oof_mape": cfg["mlflow"]["baseline_metrics"]["oof_mape"],
        "run_id": "baseline_config_fallback",
    }

    owner = os.getenv("DAGSHUB_USER_OWNER")
    repo = os.getenv("DAGSHUB_REPO_NAME")
    token = os.getenv("DAGSHUB_USER_TOKEN")
    if not all([owner, repo, token]):
        return fallback

    try:
        import dagshub
        import dagshub.auth
        from mlflow.tracking import MlflowClient

        os.environ["MLFLOW_TRACKING_USERNAME"] = owner
        os.environ["MLFLOW_TRACKING_PASSWORD"] = token
        dagshub.auth.add_app_token(token)
        dagshub.init(repo_owner=owner, repo_name=repo, mlflow=True)

        client = MlflowClient()
        model_name = cfg["mlflow"]["registered_model_name"]
        versions = client.search_model_versions(f"name='{model_name}'")
        if not versions:
            return fallback

        latest = sorted(versions, key=lambda v: int(v.version))[-1]
        run = client.get_run(latest.run_id)
        metrics = run.data.metrics
        return {
            "connected": True,
            "model_name": model_name,
            "version": latest.tags.get("release_version", str(latest.version)),
            "registry_version": str(latest.version),
            "oof_r2": metrics.get("oof_r2", fallback["oof_r2"]),
            "oof_mdape": metrics.get("oof_mdape", fallback["oof_mdape"]),
            "oof_mae_sar": metrics.get("oof_mae_sar", fallback["oof_mae_sar"]),
            "oof_mape": metrics.get("oof_mape", fallback["oof_mape"]),
            "run_id": latest.run_id,
        }
    except Exception:
        return fallback


def main() -> None:
    cfg = load_config()
    retrain_threshold = int(cfg["retraining"]["retrain_new_listings_threshold"])
    quality_gate = cfg["retraining"]["quality_gate"]

    st.title("Saudi Real Estate Multimodal MLOps Monitoring Dashboard")
    st.caption(
        f"Isolated Database: `{REQUIRED_DB_NAME}` | "
        f"Registry Model: `{cfg['mlflow']['registered_model_name']}`"
    )

    listings_df, logs_df, untrained_count, db_err = fetch_mongodb_data()
    reg = fetch_mlflow_registry_status()

    if db_err:
        st.error(f"MongoDB connection error ({REQUIRED_DB_NAME}): {db_err}")

    # --- Section A: Model Registry & Baseline Performance ---
    st.subheader("1. Production Model Registry & Quality Gate")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Active Model Version",
        f"v{reg['version']}",
        delta="DagsHub Connected" if reg["connected"] else "Config Fallback",
    )
    c2.metric(
        "5-Fold OOF R²",
        f"{reg['oof_r2']:.4f}",
        delta=f"Gate ≥ {quality_gate['min_oof_r2']}",
    )
    c3.metric(
        "5-Fold OOF MdAPE",
        f"{reg['oof_mdape']:.2f}%",
        delta=f"Gate ≤ {quality_gate['max_oof_mdape']}%",
    )
    c4.metric("5-Fold OOF MAE", f"{reg['oof_mae_sar']:,.0f} SAR")
    c5.metric("Total Listings Stored", f"{len(listings_df):,}")

    st.divider()

    # --- Section B: Continuous Training Progress Gauge ---
    col_gauge, col_summary = st.columns([1.2, 1.8])
    with col_gauge:
        st.subheader("2. Continuous Retraining Trigger")
        gauge_fig = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=untrained_count,
                delta={"reference": retrain_threshold, "position": "bottom"},
                title={"text": f"Untrained Listings / {retrain_threshold} Threshold"},
                gauge={
                    "axis": {"range": [0, max(retrain_threshold, untrained_count + 10)]},
                    "bar": {"color": "#10b981" if untrained_count >= retrain_threshold else "#3b82f6"},
                    "steps": [
                        {"range": [0, retrain_threshold * 0.5], "color": "#1e293b"},
                        {"range": [retrain_threshold * 0.5, retrain_threshold], "color": "#334155"},
                    ],
                    "threshold": {
                        "line": {"color": "#f59e0b", "width": 4},
                        "thickness": 0.75,
                        "value": retrain_threshold,
                    },
                },
            )
        )
        gauge_fig.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(gauge_fig, use_container_width=True)

        if untrained_count >= retrain_threshold:
            st.success("Retraining threshold reached! Ready to trigger automated 5-fold retraining.")
        else:
            remaining = retrain_threshold - untrained_count
            st.info(f"{remaining} more validated listings needed before triggering retraining.")

    with col_summary:
        st.subheader("3. Median Price per Sqm Across Major Saudi Cities")
        if not listings_df.empty and "city" in listings_df.columns and "price_per_sqm" in listings_df.columns:
            top_cities = listings_df["city"].value_counts().head(8).index.tolist()
            city_stats = (
                listings_df[listings_df["city"].isin(top_cities)]
                .groupby("city", as_index=False)
                .agg(
                    median_price_per_sqm=("price_per_sqm", "median"),
                    listing_count=("property_id", "count"),
                )
                .sort_values("median_price_per_sqm", ascending=False)
            )
            city_fig = px.bar(
                city_stats,
                x="city",
                y="median_price_per_sqm",
                color="listing_count",
                text_auto=".0f",
                labels={
                    "city": "City",
                    "median_price_per_sqm": "Median SAR / m²",
                    "listing_count": "Listings",
                },
                color_continuous_scale="Tealgrn",
            )
            city_fig.update_layout(height=350, margin=dict(l=20, r=20, t=20, b=30))
            st.plotly_chart(city_fig, use_container_width=True)
        else:
            st.warning("No listing data found in `saudi_real_estate_db.listings`.")

    st.divider()

    # Split live logs cleanly into single-property events vs. batch summary events
    if not logs_df.empty and "event_type" in logs_df.columns:
        batch_logs_df = logs_df[logs_df["event_type"] == "batch_valuation"].copy()
        single_logs_df = logs_df[logs_df["event_type"] != "batch_valuation"].copy()
    else:
        batch_logs_df = pd.DataFrame()
        single_logs_df = logs_df.copy()

    # --- Section C: Data Drift & Live Prediction Logs ---
    st.subheader("4. Data Drift & Distribution Comparison (Baseline vs. Live Traffic)")
    col_d1, col_d2 = st.columns(2)

    with col_d1:
        if not listings_df.empty:
            base_areas = listings_df[listings_df["source"] == "baseline_942"]["built_up_area"].dropna()
            area_frames = [pd.DataFrame({"built_up_area": base_areas, "cohort": "Baseline (942)"})]

            if not single_logs_df.empty and "input_features" in single_logs_df.columns:
                live_areas = [
                    float(f["built_up_area"])
                    for f in single_logs_df["input_features"].dropna()
                    if isinstance(f, dict) and f.get("built_up_area") is not None
                ]
                if live_areas:
                    area_frames.append(
                        pd.DataFrame({"built_up_area": live_areas, "cohort": "Live Predictions"})
                    )

            combined_areas = pd.concat(area_frames, ignore_index=True)
            area_fig = px.histogram(
                combined_areas,
                x="built_up_area",
                color="cohort",
                barmode="overlay",
                histnorm="probability density",
                nbins=30,
                title="Built-up Area Distribution Drift (m²)",
            )
            area_fig.update_layout(height=340)
            st.plotly_chart(area_fig, use_container_width=True)

    with col_d2:
        if not listings_df.empty:
            base_prices = listings_df[listings_df["source"] == "baseline_942"]["price"].dropna()
            price_frames = [pd.DataFrame({"price_sar": base_prices, "cohort": "Baseline (942)"})]

            if not single_logs_df.empty and "predicted_price_sar" in single_logs_df.columns:
                live_prices = single_logs_df["predicted_price_sar"].dropna().astype(float)
                if not live_prices.empty:
                    price_frames.append(
                        pd.DataFrame({"price_sar": live_prices, "cohort": "Live Predictions"})
                    )

            combined_prices = pd.concat(price_frames, ignore_index=True)
            price_fig = px.histogram(
                combined_prices,
                x="price_sar",
                color="cohort",
                barmode="overlay",
                histnorm="probability density",
                nbins=30,
                title="Valuation / Price Distribution Drift (SAR)",
            )
            price_fig.update_layout(height=340)
            st.plotly_chart(price_fig, use_container_width=True)

    st.subheader("5. Live Prediction Logs & Telemetry")

    st.markdown("#### Single Prediction Telemetry")
    if single_logs_df.empty:
        st.info(
            "No single-property predictions recorded yet in `saudi_real_estate_db.prediction_logs`. "
            "Submit a valuation via the FastAPI `/predict` endpoint or Gradio UI (Tab 1) to populate telemetry."
        )
    else:
        display_rows = []
        for _, row in single_logs_df.iterrows():
            feats = row.get("input_features") if isinstance(row.get("input_features"), dict) else {}
            audit = row.get("image_audit_summary") if isinstance(row.get("image_audit_summary"), dict) else {}
            display_rows.append(
                {
                    "Timestamp (UTC)": row.get("timestamp_utc"),
                    "City": feats.get("city"),
                    "District": feats.get("district"),
                    "Category": feats.get("category"),
                    "Area (m²)": feats.get("built_up_area"),
                    "Predicted (SAR)": row.get("predicted_price_sar"),
                    "SAR/m²": row.get("price_per_sqm"),
                    "Submitted Photos": audit.get("total_submitted", 0),
                    "Duplicates": audit.get("duplicates_removed", 0),
                    "CLIP Rejected": audit.get("clip_rejected", 0),
                    "Valid Used": audit.get("valid_images_used", 0),
                    "Advisor": row.get("advisor_provider"),
                }
            )
        st.dataframe(pd.DataFrame(display_rows), use_container_width=True)

    st.markdown("#### Batch File Valuation Logs (Statistical Summaries)")
    if batch_logs_df.empty:
        st.info(
            "No batch file valuations recorded yet. Run a batch via `/predict-batch` or Gradio UI (Tab 2) "
            "to log compact statistical summaries here (raw files and individual rows are never stored)."
        )
    else:
        batch_rows = []
        for _, row in batch_logs_df.iterrows():
            batch_rows.append(
                {
                    "Timestamp": row.get("timestamp_utc"),
                    "Total Rows": row.get("row_count"),
                    "Multimodal Rows": row.get("multimodal_rows"),
                    "Tabular-Only Rows": row.get("tabular_only_rows"),
                    "Mean Price (SAR)": row.get("mean_price_sar"),
                    "Median Price (SAR)": row.get("median_price_sar"),
                    "Mean SAR/m²": row.get("mean_price_per_sqm"),
                }
            )
        st.dataframe(pd.DataFrame(batch_rows), use_container_width=True)


if __name__ == "__main__":
    main()
