"""
Strictly Grounded Standalone & Post-Valuation Saudi Real Estate AI Copilot (Structured RAG).

Features:
  - Live cached market summary from `saudi_real_estate_db.listings` (TTL 5 minutes, strict DB isolation)
  - Resilient Gemini Flash failover chain (`gemini-3.6-flash` -> `gemini-2.5-flash-lite` ->
    `gemini-3.8-flash` -> `gemini-3.5-flash-lite` -> `gemini-2.0-flash`) with 12s per-model timeout
  - Multi-turn conversation memory (sliding window of last 10 chat turns)
  - Shared Tab 1 valuation session context (works seamlessly standalone AND post-valuation)
  - Progressive disclosure (warm plain language by default, deep MLOps specs on technical questions)
  - Strict geographic, category, sample-size transparency & zero-hallucination guardrails
  - Deterministic offline fallback grounded exclusively in cached DB statistics
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Any, Iterator

import numpy as np
import pandas as pd

from src.config_loader import REPO_ROOT, get_isolated_mongodb, load_config, load_env

logger = logging.getLogger(__name__)

MARKET_CACHE_TTL_SEC = 300  # 5 minutes
LOW_SAMPLE_CITY_THRESHOLD = 50
MAX_HISTORY_TURNS = 10
REQUEST_TIMEOUT_MS = 10000  # 10s (Google Gemini API minimum allowed deadline)
MAX_OUTPUT_TOKENS = 1200

# English/Arabic aliases to help detect city references cleanly in user queries and sample lookups
CITY_ALIASES: dict[str, str] = {
    "riyadh": "الرياض",
    "الرياض": "الرياض",
    "jeddah": "جدة",
    "جدة": "جدة",
    "جده": "جدة",
    "khobar": "الخبر",
    "al khobar": "الخبر",
    "al-khobar": "الخبر",
    "الخبر": "الخبر",
    "dammam": "الدمام",
    "الدمام": "الدمام",
    "makkah": "مكة المكرمة",
    "mecca": "مكة المكرمة",
    "مكة": "مكة المكرمة",
    "مكة المكرمة": "مكة المكرمة",
    "madinah": "المدينة المنورة",
    "medina": "المدينة المنورة",
    "المدينة": "المدينة المنورة",
    "المدينة المنورة": "المدينة المنورة",
    "jazan": "جازان",
    "jizan": "جازان",
    "جازان": "جازان",
    "taif": "الطائف",
    "al taif": "الطائف",
    "الطائف": "الطائف",
    "buraidah": "بريدة",
    "buraydah": "بريدة",
    "بريدة": "بريدة",
    "dhahran": "الظهران",
    "الظهران": "الظهران",
}

_MARKET_CACHE_LOCK = threading.Lock()
_MARKET_CACHE: dict[str, Any] = {"expires_at": 0.0, "summary": None}


def clean_latex_unicode(text: str) -> str:
    """Replace raw LaTeX math artifacts like `$\\pm 9.21\\%$` with clean Unicode `±`."""
    if not text:
        return ""
    cleaned = re.sub(
        r"\$\s*\\pm\s*([^$]+?)\s*\$",
        lambda m: "±" + m.group(1).replace(r"\%", "%").strip(),
        text,
    )
    cleaned = re.sub(r"\$\s*([^$]*?\\pm[^$]*?)\s*\$", lambda m: m.group(1).replace(r"\pm", "±").replace(r"\%", "%"), cleaned)
    cleaned = cleaned.replace(r"\pm", "±").replace(r"\%", "%")
    return cleaned


def _summarize_dataframe(df: pd.DataFrame, source_label: str) -> dict[str, Any]:
    """Compute structured per-city, per-district, and per-category market statistics."""
    if df.empty:
        return {
            "source": source_label,
            "total_listings": 0,
            "primary_cities": [],
            "city_stats": {},
            "category_stats": {},
            "overall": {},
        }

    work = df.copy()
    work["price"] = pd.to_numeric(work["price"], errors="coerce")
    work["built_up_area"] = pd.to_numeric(work["built_up_area"], errors="coerce")
    if "price_per_sqm" not in work.columns:
        work["price_per_sqm"] = work["price"] / work["built_up_area"].replace(0, np.nan)
    else:
        work["price_per_sqm"] = pd.to_numeric(work["price_per_sqm"], errors="coerce")

    work = work.dropna(subset=["price", "built_up_area"])

    # Category summary (only residential apartments & floors)
    cat_stats: dict[str, Any] = {}
    for cat, grp in work.groupby("category"):
        cat_stats[str(cat)] = {
            "count": int(len(grp)),
            "median_price_sar": round(float(grp["price"].median()), 0),
            "median_price_per_sqm": round(float(grp["price_per_sqm"].median()), 0),
            "median_area_sqm": round(float(grp["built_up_area"].median()), 1),
        }

    # Per-city summary + top districts per city
    city_stats: dict[str, Any] = {}
    city_counts = work["city"].value_counts()
    for city_name, cnt in city_counts.items():
        city_str = str(city_name).strip()
        grp = work[work["city"] == city_name]
        count_int = int(cnt)
        if count_int >= 100:
            tier = "data_rich"
        elif count_int >= LOW_SAMPLE_CITY_THRESHOLD:
            tier = "moderate"
        else:
            tier = "low_sample"

        top_districts: list[dict[str, Any]] = []
        if "district" in grp.columns:
            for dist_name, dcnt in grp["district"].value_counts().head(5).items():
                dgrp = grp[grp["district"] == dist_name]
                top_districts.append(
                    {
                        "district": str(dist_name).strip(),
                        "listing_count": int(dcnt),
                        "median_price_sar": round(float(dgrp["price"].median()), 0),
                        "median_price_per_sqm": round(float(dgrp["price_per_sqm"].median()), 0),
                    }
                )

        city_stats[city_str] = {
            "listing_count": count_int,
            "data_density_tier": tier,
            "median_price_sar": round(float(grp["price"].median()), 0),
            "mean_price_sar": round(float(grp["price"].mean()), 0),
            "min_price_sar": round(float(grp["price"].min()), 0),
            "max_price_sar": round(float(grp["price"].max()), 0),
            "median_price_per_sqm": round(float(grp["price_per_sqm"].median()), 0),
            "median_area_sqm": round(float(grp["built_up_area"].median()), 1),
            "top_districts": top_districts,
        }

    # Primary cities (>= 2 listings) vs sparse single-listing cities
    primary_cities = [c for c, s in city_stats.items() if s["listing_count"] >= 2]
    sparse_cities = [c for c, s in city_stats.items() if s["listing_count"] == 1]

    return {
        "source": source_label,
        "total_listings": int(len(work)),
        "primary_cities": primary_cities,
        "sparse_single_listing_cities": sparse_cities,
        "city_stats": city_stats,
        "category_stats": cat_stats,
        "overall": {
            "median_price_sar": round(float(work["price"].median()), 0),
            "mean_price_sar": round(float(work["price"].mean()), 0),
            "median_price_per_sqm": round(float(work["price_per_sqm"].median()), 0),
            "min_price_sar": round(float(work["price"].min()), 0),
            "max_price_sar": round(float(work["price"].max()), 0),
            "median_area_sqm": round(float(work["built_up_area"].median()), 1),
        },
    }


def _load_local_baseline_fallback(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fallback to local baseline pickle splits if MongoDB is temporarily unreachable."""
    feat_dir = REPO_ROOT / cfg["paths"]["extracted_features_dir"]
    frames = []
    for name in ("train_df.pkl", "val_df.pkl", "test_df.pkl"):
        p = feat_dir / name
        if p.exists():
            frames.append(pd.read_pickle(p))
    if frames:
        return _summarize_dataframe(pd.concat(frames, ignore_index=True), source_label="local_baseline_942")

    return {
        "source": "static_config_fallback",
        "total_listings": 942,
        "primary_cities": ["الرياض", "جدة", "الخبر", "الدمام", "مكة المكرمة", "جازان", "المدينة المنورة", "الطائف"],
        "sparse_single_listing_cities": [],
        "city_stats": {
            "الرياض": {"listing_count": 381, "data_density_tier": "data_rich"},
            "جدة": {"listing_count": 306, "data_density_tier": "data_rich"},
            "الخبر": {"listing_count": 74, "data_density_tier": "moderate"},
            "الدمام": {"listing_count": 63, "data_density_tier": "moderate"},
            "مكة المكرمة": {"listing_count": 58, "data_density_tier": "moderate"},
            "جازان": {"listing_count": 33, "data_density_tier": "low_sample"},
            "المدينة المنورة": {"listing_count": 11, "data_density_tier": "low_sample"},
            "الطائف": {"listing_count": 3, "data_density_tier": "low_sample"},
        },
        "category_stats": {
            "apartment": {"count": 756},
            "floor": {"count": 186},
        },
        "overall": {},
    }


def get_cached_market_summary(
    cfg: dict[str, Any] | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """
    Fetch and cache (TTL = 5 minutes) structured market statistics strictly from
    `saudi_real_estate_db.listings` (with graceful local fallback if offline).
    """
    now = time.monotonic()
    if not force_refresh and _MARKET_CACHE["summary"] is not None and now < _MARKET_CACHE["expires_at"]:
        return _MARKET_CACHE["summary"]

    with _MARKET_CACHE_LOCK:
        now = time.monotonic()
        if not force_refresh and _MARKET_CACHE["summary"] is not None and now < _MARKET_CACHE["expires_at"]:
            return _MARKET_CACHE["summary"]

        config = cfg or load_config()
        client = None
        summary: dict[str, Any] | None = None
        try:
            client, db = get_isolated_mongodb(config, timeout_ms=5000)
            assert db.name == "saudi_real_estate_db"
            listings_col = db[config["mongodb"]["listings_collection"]]
            docs = list(
                listings_col.find(
                    {},
                    {
                        "_id": 0,
                        "price": 1,
                        "built_up_area": 1,
                        "price_per_sqm": 1,
                        "category": 1,
                        "bedrooms": 1,
                        "city": 1,
                        "district": 1,
                        "property_age": 1,
                        "source": 1,
                        "trained": 1,
                    },
                )
            )
            if docs:
                summary = _summarize_dataframe(
                    pd.DataFrame(docs),
                    source_label="saudi_real_estate_db.listings",
                )
        except Exception as exc:
            logger.warning("Could not refresh market cache from MongoDB (%s); using local fallback.", exc)
        finally:
            if client is not None:
                client.close()

        if summary is None:
            summary = _load_local_baseline_fallback(config)

        _MARKET_CACHE["summary"] = summary
        _MARKET_CACHE["expires_at"] = time.monotonic() + MARKET_CACHE_TTL_SEC
        return summary


def get_city_sample_info(city: str, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Return exact sample-size & density metadata for a city so both GeminiAdvisor and
    RealEstateCopilot can transparently note lower-sample cities vs. data-rich hubs.
    """
    summary = get_cached_market_summary(cfg=cfg)
    city_clean = str(city or "").strip()
    canonical = CITY_ALIASES.get(city_clean.lower(), city_clean)
    stats = summary.get("city_stats", {}).get(canonical)

    riyadh_n = summary.get("city_stats", {}).get("الرياض", {}).get("listing_count", 381)
    jeddah_n = summary.get("city_stats", {}).get("جدة", {}).get("listing_count", 306)

    if stats is None:
        return {
            "city": canonical,
            "listing_count": 0,
            "is_low_sample": True,
            "data_density_tier": "unseen_or_zero",
            "riyadh_count": riyadh_n,
            "jeddah_count": jeddah_n,
        }

    count = int(stats.get("listing_count", 0))
    return {
        "city": canonical,
        "listing_count": count,
        "is_low_sample": count < LOW_SAMPLE_CITY_THRESHOLD,
        "data_density_tier": stats.get("data_density_tier", "low_sample" if count < LOW_SAMPLE_CITY_THRESHOLD else "moderate"),
        "median_price_sar": stats.get("median_price_sar"),
        "median_price_per_sqm": stats.get("median_price_per_sqm"),
        "riyadh_count": riyadh_n,
        "jeddah_count": jeddah_n,
    }


def _normalize_history(history: list[Any] | None) -> list[dict[str, str]]:
    """Normalize Gradio 6 message dicts (or legacy [user, bot] pairs) into role/content dicts."""
    normalized: list[dict[str, str]] = []
    for item in history or []:
        if isinstance(item, dict) and "role" in item and "content" in item:
            role = str(item["role"]).strip().lower()
            content = item["content"]
            if isinstance(content, list):
                # Gradio 6 rich content blocks
                parts = []
                for block in content:
                    if isinstance(block, dict) and "text" in block:
                        parts.append(str(block["text"]))
                    else:
                        parts.append(str(block))
                text = "\n".join(parts).strip()
            else:
                text = str(content).strip()
            if role in ("user", "assistant", "model") and text:
                normalized.append(
                    {"role": "assistant" if role == "model" else role, "content": text}
                )
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            u_msg, a_msg = item
            if u_msg:
                normalized.append({"role": "user", "content": str(u_msg).strip()})
            if a_msg:
                normalized.append({"role": "assistant", "content": str(a_msg).strip()})
    # Keep sliding window of last 10 turns (20 messages max)
    return normalized[-(MAX_HISTORY_TURNS * 2) :]


class RealEstateCopilot:
    """Strictly data-grounded, multi-turn bilingual Saudi Real Estate AI Copilot."""

    DEFAULT_MODEL_CHAIN: tuple[str, ...] = (
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
        "gemini-3.7-flash",
    )

    def __init__(
        self,
        model_name: str | None = None,
        cfg: dict[str, Any] | None = None,
        timeout_ms: int = REQUEST_TIMEOUT_MS,
    ) -> None:
        load_env()
        self.cfg = cfg or load_config()
        env_model = os.getenv("GEMINI_MODEL", "").strip()
        self.model_name = model_name or env_model or self.DEFAULT_MODEL_CHAIN[0]
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.timeout_ms = int(timeout_ms)

    def _build_system_instruction(
        self,
        market_summary: dict[str, Any],
        latest_valuation: dict[str, Any] | None,
    ) -> str:
        # Compact JSON representation of live DB statistics (prevents hallucination)
        compact_cities = {}
        for city, st in market_summary.get("city_stats", {}).items():
            compact_cities[city] = {
                "listing_count": st.get("listing_count"),
                "density": st.get("data_density_tier"),
                "median_price_sar": st.get("median_price_sar"),
                "median_price_per_sqm": st.get("median_price_per_sqm"),
                "min_price_sar": st.get("min_price_sar"),
                "max_price_sar": st.get("max_price_sar"),
                "top_districts": st.get("top_districts", [])[:4],
            }

        market_json = json.dumps(
            {
                "data_source": market_summary.get("source"),
                "total_validated_listings": market_summary.get("total_listings"),
                "supported_categories": market_summary.get("category_stats"),
                "overall_market": market_summary.get("overall"),
                "cities": compact_cities,
            },
            ensure_ascii=False,
        )

        if latest_valuation:
            feats = latest_valuation.get("sanitized_features", {})
            audit = latest_valuation.get("image_audit_summary", {})
            city_info = get_city_sample_info(feats.get("city", ""), cfg=self.cfg)
            val_block = json.dumps(
                {
                    "status": "ACTIVE_TAB1_VALUATION",
                    "property": {
                        "city": feats.get("city"),
                        "district": feats.get("district"),
                        "category": feats.get("category"),
                        "category_ar": "شقة" if feats.get("category") == "apartment" else "دور",
                        "built_up_area_sqm": feats.get("built_up_area"),
                        "bedrooms": feats.get("bedrooms"),
                        "property_age_years": feats.get("property_age"),
                        "city_dataset_sample_count": city_info.get("listing_count"),
                        "city_data_density": city_info.get("data_density_tier"),
                    },
                    "valuation": {
                        "predicted_price_sar": latest_valuation.get("predicted_price_sar"),
                        "confidence_low_sar": latest_valuation.get("confidence_low_sar"),
                        "confidence_high_sar": latest_valuation.get("confidence_high_sar"),
                        "confidence_margin_pct": latest_valuation.get("confidence_margin_pct", 9.21),
                        "price_per_sqm": latest_valuation.get("price_per_sqm"),
                        "lgbm_tabular_price_sar": latest_valuation.get("lgbm_price_sar"),
                        "multimodal_nn_price_sar": latest_valuation.get("nn_price_sar"),
                    },
                    "image_audit": {
                        "total_submitted": audit.get("total_submitted", 0),
                        "duplicates_removed": audit.get("duplicates_removed", 0),
                        "clip_rejected": audit.get("clip_rejected", 0),
                        "valid_images_used": audit.get("valid_images_used", 0),
                    },
                },
                ensure_ascii=False,
            )
        else:
            val_block = json.dumps(
                {
                    "status": "NO_TAB1_VALUATION_YET",
                    "note": "The user has not run a single-property valuation in Tab 1 yet during this session. Answer general platform and market questions seamlessly, and gently mention they can run a custom estimate in Tab 1 (Single Property) or Tab 2 (Batch File) whenever they want.",
                },
                ensure_ascii=False,
            )

        return f"""You are the **Saudi Real Estate Multimodal AI Copilot (مستشار السوق العقاري الذكي)**.
You help everyday Saudi property buyers, sellers, brokers, investors, AND technical AI/ML engineers understand the platform, explore verified Saudi market numbers, and discuss property valuations.

LANGUAGE & FORMATTING RULES (STRICT):
- Respond **EXCLUSIVELY** in the language of the user's message, with equal analytical depth, full structured Markdown tables, district breakdowns, and actionable insights in BOTH English and Arabic:
  * If the user writes in **English**, deliver a complete, thorough, well-structured English response with full Markdown tables and database numbers (never a brief summary), and do NOT append an Arabic translation or Arabic summary unless requested.
  * If the user writes in **Arabic**, deliver a complete, thorough, well-structured Arabic response with full Markdown tables and database numbers, using natural Arabic property terms (`شقة` for apartment, `دور` for floor — NEVER raw English `apartment` or `floor` inside Arabic prose), and do NOT append a redundant English summary unless explicitly requested.
  * Only provide a bilingual response if the user explicitly writes in both languages or explicitly asks for both languages.
- NEVER output raw LaTeX like `$\\pm 9.21\\%$` or `\\pm`. Always use clean plain Unicode `±` (e.g. `±9.21%`).

PROGRESSIVE DISCLOSURE RULES (NON-TECHNICAL vs. TECHNICAL USERS):
1. **Default Mode (Everyday Users)**: Speak warmly, clearly, and free of heavy ML jargon. Explain things in practical real estate terms.
   - If a technical reason is genuinely needed to explain *why* something happened (e.g., why a floor plan/promotional flyer image was excluded, or why photos shifted the estimate above the area-only baseline), explain it simply in plain everyday words (e.g., "our photo filter automatically skips floor plans, 3D mockups, and ad flyers so only real interior/exterior photos affect the price").
2. **Technical / Engineering Mode (Triggered when the user asks technical, AI, data science, or MLOps questions)**:
   - Automatically provide accurate, deep engineering details about this exact production system:
     * **Ensemble Architecture**: 5-fold Stratified Cross-Validation Hybrid Ensemble blending **50% LightGBM** (`LGBMRegressor`, Huber objective alpha=0.5, 350 trees, lr=0.03, 15 leaves, tabular-only) + **50% Dual-Stream Multimodal Neural Network** (Tabular branch `Dense(64, relu, L2=1e-3) -> BN -> Dropout(0.3) -> Dense(32)` + Vision branch `1280 -> Dense(64) -> BN -> Dropout(0.3) -> Dense(32)` -> Late Fusion `Concat -> Dense(32) -> Dropout(0.2) -> Linear(1)` predicting `log1p(price)`, Huber delta=0.5, inverted via `expm1`).
     * **3-Stage Vision Pipeline**: (A) Resize to <=512px + Dual-layer deduplication (exact **MD5** + 64-bit perceptual **dHash**); (B) Single-batch **Binary Zero-Shot CLIP** (`openai/clip-vit-base-patch32`, decoupled thresholds: `>= 0.54` during unattended scraping/retraining and `>= 0.48` during live user inference) rejecting floor plans, CGI renders, and flyers; (C) **EfficientNetB0** (`imagenet`, `include_top=False`, `pooling='avg'`, capped at **8 valid photos**, mean-pooled into a `1280`-dim float32 embedding, zero-vector fallback).
     * **Tabular Features**: 5 numeric (`built_up_area`, `bedrooms`, `property_age`, `lat`, `lng`) scaled per fold with `RobustScaler`, and 3 categorical (`category`, `city`, `district`) encoded per fold with `OneHotEncoder(handle_unknown='ignore')`.
     * **Verified Baseline 5-Fold Benchmark (942 listings)**: **OOF R² = 0.6551**, **OOF MdAPE = 9.21%** (used as the ±9.21% confidence interval), **OOF MAE = 122,904 SAR**, **OOF MAPE = 13.42%**.
     * **Production MLOps & Structured RAG**: Strictly isolated MongoDB Atlas database (`saudi_real_estate_db`), DagsHub + MLflow Model Registry (`v1.0`), FastAPI (`/health`, `/predict`, `/predict-batch`, `/monitoring/summary`), Gradio Studio (Tab 1 Single Property + Tab 2 Guardrailed Batch up to 500 tabular / 30 image-backed / 25 MB ZIP + Tab 3 Structured RAG Copilot), Streamlit drift dashboard, and continuous retraining trigger at 300 new listings gated by `OOF R² >= 0.63` and `OOF MdAPE <= 10.5%`.

STRICT SCOPE, GEOGRAPHIC, CATEGORY & SAMPLE-SIZE TRANSPARENCY RULES:
1. **Supported Scope**: Explicitly note when relevant that the platform currently covers ONLY the active Saudi cities indexed in our validated database (~9 primary Saudi cities: الرياض، جدة، الخبر، الدمام، مكة المكرمة، جازان، المدينة المنورة، الطائف، بريدة + any active cities listed in the JSON below) and ONLY residential **apartments (`شقة`)** and **floors (`دور`)** due to validated dataset availability (NOT villas, commercial real estate, or raw land).
2. **Sample-Size Honesty**: ALWAYS check `listing_count` in the database summary below. Whenever citing stats or discussing estimates for cities with smaller sample sizes (especially `< 50` listings, such as المدينة المنورة with 11, الطائف with 3, جازان with 33, etc.) compared to data-rich hubs like الرياض (`381`) or جدة (`306`), EXPLICITLY mention the city's exact `listing_count` and state clearly that figures for smaller-sample cities are more indicative than those for Riyadh or Jeddah.
3. **ZERO-HALLUCINATION GUARDRAIL (CRITICAL)**:
   - NEVER invent, guess, or estimate market prices, district averages, rental yields, or listing counts for cities NOT present in the JSON below (e.g., أبها / Abha, تبوك / Tabuk, حائل / Hail, الأحساء / Al-Ahsa, نيوم / NEOM, دبي / Dubai, etc.) or for unsupported property types (villas, land, commercial).
   - If asked about an unsupported city, district not in the JSON, or unsupported property type, politely and clearly state that our validated database does not currently cover that city/type, and list the supported cities and types (`شقة` / `دور`) instead.
   - ONLY cite numbers that appear verbatim in `LIVE_DATABASE_SUMMARY` or `CURRENT_SESSION_VALUATION` below.
4. **Multi-Turn Memory**: Use the conversation history naturally to resolve pronouns ("there", "it", "compare them", "فيها", "قارن بينهم", etc.) and stay consistent across turns.

LIVE_DATABASE_SUMMARY (from `saudi_real_estate_db.listings`, cached TTL 5 min):
{market_json}

CURRENT_SESSION_VALUATION (shared from Tab 1):
{val_block}
"""

    def _deterministic_fallback(
        self,
        message: str,
        history: list[dict[str, str]],
        market_summary: dict[str, Any],
        latest_valuation: dict[str, Any] | None,
        reason: str,
    ) -> dict[str, Any]:
        """Grounded deterministic fallback strictly using cached DB stats (zero hallucination)."""
        msg_lower = message.lower()
        is_arabic = bool(re.search(r"[\u0600-\u06FF]", message))
        city_stats = market_summary.get("city_stats", {})
        total_n = market_summary.get("total_listings", 942)
        primary_list = market_summary.get("primary_cities", [])[:9]

        # Detect out-of-scope Saudi/regional cities explicitly
        unsupported_cities = [
            "أبها", "abha", "تبوك", "tabuk", "حائل", "hail", "الأحساء", "al-ahsa", "ahsa",
            "نجران", "najran", "الباحة", "baha", "ينبع", "yanbu", "الجبيل", "jubail",
            "نيوم", "neom", "دبي", "dubai", "القصيم", "qassim",
        ]
        for ucity in unsupported_cities:
            if ucity in msg_lower:
                if is_arabic:
                    reply = (
                        f"عذراً، قاعدة البيانات الموثّقة حالياً ({total_n} إعلاناً) لا تغطي هذه المدينة بعد، "
                        f"ولا نقدم تقديرات غير مدعومة بالبيانات. تغطي المنصة حالياً الشقق السكنية (`شقة`) والأدوار (`دور`) فقط في المدن المدعومة: "
                        f"{'، '.join(primary_list)}."
                    )
                else:
                    reply = (
                        f"Sorry — our validated database ({total_n} listings) does not currently cover that city, "
                        "and I will not guess unsupported prices. The platform currently supports residential apartments (`شقة`) "
                        f"and floors (`دور`) across our active Saudi cities: {', '.join(primary_list)}."
                    )
                return {"reply": reply, "provider": "deterministic_fallback", "fallback_reason": reason}

        # Technical question detection
        tech_keywords = [
            "lightgbm", "neural", "nn", "clip", "efficientnet", "architecture", "mlops",
            "model", "oof", "r2", "mdape", "rag", "كيف يعمل النموذج", "خوارزم", "المعمارية", "الذكاء الاصطناعي",
        ]
        if any(k in msg_lower for k in tech_keywords):
            if is_arabic:
                reply = (
                    "تعتمد المنصة على **نظام هجين من 5 طيات (5-Fold Hybrid Ensemble)** يجمع بالتساوي بين:\n"
                    "- **50% LightGBM** للبيانات الجدولية (المساحة، الغرف، العمر، الإحداثيات، المدينة والحي).\n"
                    "- **50% شبكة عصبية مزدوجة المسار (Dual-Stream Multimodal NN)** تدمج البيانات الجدولية مع متجه بصري (1280 بُعداً) من **EfficientNetB0**.\n"
                    "- **تدقيق الصور من 3 مراحل**: حذف التكرار عبر `MD5 + dHash` ← فلترة **CLIP** (`prob > 0.52`) لاستبعاد المخططات والإعلانات ← استخلاص الخصائص لحد أقصى 8 صور حقيقية.\n"
                    f"- **الأداء المرجعي (5-Fold على {total_n} عقاراً)**: `OOF R² = 0.6551` و`OOF MdAPE = 9.21%` (وهو أساس نطاق الثقة ±9.21%)."
                )
            else:
                reply = (
                    "Under the hood, the platform runs a **5-Fold Stratified Hybrid Ensemble**:\n"
                    "- **50% LightGBM** (`LGBMRegressor`, Huber loss) on tabular features (`built_up_area`, `bedrooms`, `property_age`, `lat`, `lng`, `category`, `city`, `district`) with per-fold `RobustScaler` + `OneHotEncoder`.\n"
                    "- **50% Dual-Stream Multimodal NN** fusing tabular features with a 1280-dim **EfficientNetB0** visual embedding (log-price target `log1p`, inverted via `expm1`).\n"
                    "- **3-Stage Vision Pipeline**: resize <=512px + `MD5/dHash` deduplication → batched binary zero-shot **CLIP** (`prob_valid > 0.52`) rejecting floor plans, CGI renders, and flyers → batched **EfficientNetB0** (max 8 valid photos).\n"
                    f"- **Baseline 5-Fold OOF Metrics ({total_n} listings)**: `OOF R² = 0.6551`, `OOF MdAPE = 9.21%` (±9.21% confidence range), `OOF MAE = 122,904 SAR`."
                )
            return {"reply": reply, "provider": "deterministic_fallback", "fallback_reason": reason}

        # Latest Tab 1 valuation discussion
        val_keywords = ["تقييم", "التفاوض", "تفاوض", "negotiate", "valuation", "my property", "عقاري", "السعر العادل"]
        if latest_valuation and any(k in msg_lower for k in val_keywords):
            feats = latest_valuation.get("sanitized_features", {})
            c_info = get_city_sample_info(feats.get("city", ""), cfg=self.cfg)
            cat_ar = "شقة" if feats.get("category") == "apartment" else "دور"
            sample_note_ar = (
                f" (ملاحظة: عدد العينات المتاحة لمدينة {feats.get('city')} هو {c_info['listing_count']} إعلاناً مقارنة بالرياض {c_info['riyadh_count']} وجدة {c_info['jeddah_count']}، لذا يُعد التقدير استرشادياً)."
                if c_info["is_low_sample"]
                else f" (مبني على عينة قوية من {c_info['listing_count']} إعلاناً في {feats.get('city')})."
            )
            sample_note_en = (
                f" (Note: {feats.get('city')} has {c_info['listing_count']} listings in our database compared to Riyadh's {c_info['riyadh_count']} and Jeddah's {c_info['jeddah_count']}, so treat this as indicative.)"
                if c_info["is_low_sample"]
                else f" (Backed by {c_info['listing_count']} validated listings in {feats.get('city')}.)"
            )
            if is_arabic:
                reply = (
                    f"بناءً على آخر تقييم أجريته في التبويب الأول ({cat_ar} في {feats.get('city')} — حي {feats.get('district')} بمساحة {feats.get('built_up_area')} م²):\n"
                    f"- **القيمة التقديرية**: **{latest_valuation['predicted_price_sar']:,.0f} ريال** ({latest_valuation['price_per_sqm']:,.0f} ريال/م²).\n"
                    f"- **نطاق التفاوض العادل (±9.21%)**: من **{latest_valuation['confidence_low_sar']:,.0f}** إلى **{latest_valuation['confidence_high_sar']:,.0f} ريال**.\n"
                    f"- **نصيحة عملية**: إذا كنت مشترياً فابدأ التفاوض قرب الحد الأدنى ({latest_valuation['confidence_low_sar']:,.0f} ريال)، وإذا كنت بائعاً فاعرض العقار قرب القيمة الوسطية مع إبراز جودة التشطيب{sample_note_ar}"
                )
            else:
                reply = (
                    f"Based on your latest Tab 1 valuation ({feats.get('category')} in {feats.get('city')} — {feats.get('district')}, {feats.get('built_up_area')} m²):\n"
                    f"- **Estimated Fair Value**: **{latest_valuation['predicted_price_sar']:,.0f} SAR** ({latest_valuation['price_per_sqm']:,.0f} SAR/m²).\n"
                    f"- **Fair Negotiation Band (±9.21%)**: **{latest_valuation['confidence_low_sar']:,.0f} – {latest_valuation['confidence_high_sar']:,.0f} SAR**.\n"
                    f"- **Practical Tip**: Buyers can anchor near the lower bound ({latest_valuation['confidence_low_sar']:,.0f} SAR), while sellers can justify pricing near the midpoint when finishes are well-maintained{sample_note_en}"
                )
            return {"reply": reply, "provider": "deterministic_fallback", "fallback_reason": reason}

        # City comparison / stats lookup
        mentioned_cities = []
        for alias, canon in CITY_ALIASES.items():
            if alias in msg_lower and canon in city_stats and canon not in mentioned_cities:
                mentioned_cities.append(canon)

        if mentioned_cities:
            lines = []
            for c in mentioned_cities:
                s = city_stats[c]
                n = s["listing_count"]
                med_sqm = s.get("median_price_per_sqm", 0)
                med_p = s.get("median_price_sar", 0)
                note = (
                    f" (عينة صغيرة: {n} إعلاناً — مؤشر استرشادي)"
                    if n < LOW_SAMPLE_CITY_THRESHOLD and is_arabic
                    else (
                        f" (smaller sample: {n} listings — indicative)"
                        if n < LOW_SAMPLE_CITY_THRESHOLD
                        else (f" ({n} إعلاناً)" if is_arabic else f" ({n} listings)")
                    )
                )
                if is_arabic:
                    lines.append(f"- **{c}**{note}: الوسيط **{med_sqm:,.0f} ريال/م²** | وسيط السعر **{med_p:,.0f} ريال**")
                else:
                    lines.append(f"- **{c}**{note}: median **{med_sqm:,.0f} SAR/m²** | median price **{med_p:,.0f} SAR**")
            header = (
                f"إليك إحصاءات قاعدة البيانات الموثّقة ({total_n} إعلاناً للشقق والأدوار فقط):"
                if is_arabic
                else f"Here are the verified database statistics ({total_n} apartment & floor listings):"
            )
            return {
                "reply": header + "\n" + "\n".join(lines),
                "provider": "deterministic_fallback",
                "fallback_reason": reason,
            }

        # General platform overview
        if is_arabic:
            reply = (
                f"مرحباً بك في **منصة التقييم العقاري السعودي الذكي**! نساعدك على تقدير القيمة العادلة للعقارات السكنية "
                f"(**الشقق `شقة` والأدوار `دور` فقط**) في المدن السعودية المدعومة ({'، '.join(primary_list)}) بناءً على **{total_n} إعلاناً موثّقاً**.\n"
                "- **التبويب الأول**: تقييم عقار واحد مع تحليل صور العقار تلقائياً (واستبعاد المخططات والإعلانات غير الحقيقية).\n"
                "- **التبويب الثاني**: تقييم جماعي لملفات CSV/Excel (حتى 500 عقار بدون صور أو 30 عقاراً بصور).\n"
                "- **التبويب الثالث (هنا)**: اسألني عن متوسط الأسعار في المدن المدعومة أو ناقش نتيجة تقييمك الأخير."
            )
        else:
            reply = (
                f"Welcome to the **Saudi Real Estate Multimodal AI Platform**! We estimate fair market values for "
                f"residential **apartments (`شقة`) and floors (`دور`) only** across our supported Saudi cities "
                f"({', '.join(primary_list)}), grounded in **{total_n} validated listings**.\n"
                "- **Tab 1**: Single-property valuation with automatic photo auditing (filtering out floor plans and flyers).\n"
                "- **Tab 2**: Batch CSV/Excel valuation (up to 500 tabular-only rows or 30 image-backed rows).\n"
                "- **Tab 3 (here)**: Ask about verified city/district prices, sample sizes, or your latest Tab 1 valuation."
            )
        return {"reply": reply, "provider": "deterministic_fallback", "fallback_reason": reason}

    def _build_gen_config(
        self,
        system_instruction: str,
        use_thinking_budget_zero: bool = True,
    ):
        from google.genai import types

        kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": 0.25,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        }
        if use_thinking_budget_zero:
            try:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            except Exception:
                pass
        return types.GenerateContentConfig(**kwargs)

    def _build_contents(
        self,
        clean_history: list[dict[str, str]],
        user_text: str,
    ):
        from google.genai import types

        contents: list[types.Content] = []
        for turn in clean_history:
            role = "user" if turn["role"] == "user" else "model"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=turn["content"])],
                )
            )
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_text)],
            )
        )
        return contents

    def stream_chat(
        self,
        message: str,
        history: list[Any] | None = None,
        latest_valuation: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """
        Stream incremental response chunks from the resilient Gemini Flash failover chain
        (8s per-model timeout, thinking_budget=0, max_output_tokens=1200) so the first words
        appear within ~1s while preserving full structured analytical depth.
        """
        user_text = (message or "").strip()
        if not user_text:
            yield {
                "reply": "يرجى كتابة سؤالك العقاري وسأساعدك فوراً. | Please enter your real estate question.",
                "provider": "empty_prompt",
                "fallback_reason": None,
                "total_listings_grounded": 0,
                "done": True,
            }
            return

        market_summary = get_cached_market_summary(cfg=self.cfg)
        clean_history = _normalize_history(history)
        total_grounded = market_summary.get("total_listings", 0)

        if not self.api_key:
            fb = self._deterministic_fallback(
                user_text, clean_history, market_summary, latest_valuation, "GEMINI_API_KEY not configured"
            )
            fb["total_listings_grounded"] = total_grounded
            fb["done"] = True
            yield fb
            return

        from google import genai
        from google.genai import types

        system_instruction = self._build_system_instruction(market_summary, latest_valuation)
        client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=self.timeout_ms),
        )
        contents = self._build_contents(clean_history, user_text)
        gen_config_fast = self._build_gen_config(system_instruction, use_thinking_budget_zero=True)
        gen_config_plain = self._build_gen_config(system_instruction, use_thinking_budget_zero=False)

        candidate_models = list(dict.fromkeys([self.model_name, *self.DEFAULT_MODEL_CHAIN]))
        last_error = "unknown error"

        for candidate in candidate_models:
            # Try with thinking_budget=0 first; if a model rejects thinking_config (400), retry without it
            for attempt_cfg in (gen_config_fast, gen_config_plain):
                accumulated = ""
                try:
                    stream = client.models.generate_content_stream(
                        model=candidate,
                        contents=contents,
                        config=attempt_cfg,
                    )
                    for chunk in stream:
                        delta = getattr(chunk, "text", None)
                        if delta:
                            accumulated += delta
                            yield {
                                "reply": clean_latex_unicode(accumulated),
                                "provider": candidate,
                                "fallback_reason": None,
                                "total_listings_grounded": total_grounded,
                                "done": False,
                            }
                    if not accumulated.strip():
                        raise ValueError(f"Empty streamed response from Gemini model '{candidate}'")

                    yield {
                        "reply": clean_latex_unicode(accumulated.strip()),
                        "provider": candidate,
                        "fallback_reason": None,
                        "total_listings_grounded": total_grounded,
                        "done": True,
                    }
                    return
                except Exception as exc:
                    last_error = str(exc)
                    # If we already emitted partial content, finish cleanly rather than restarting mid-answer
                    if accumulated.strip():
                        yield {
                            "reply": clean_latex_unicode(accumulated.strip()),
                            "provider": candidate,
                            "fallback_reason": None,
                            "total_listings_grounded": total_grounded,
                            "done": True,
                        }
                        return
                    if (
                        attempt_cfg is gen_config_fast
                        and ("400" in last_error or "invalid_argument" in last_error.lower() or "thinking" in last_error.lower())
                    ):
                        logger.debug("Model '%s' rejected thinking_config; retrying without it.", candidate)
                        continue
                    logger.warning(
                        "Copilot streaming model '%s' failed (%s); trying next fallback.",
                        candidate,
                        exc,
                    )
                    break

        fb = self._deterministic_fallback(
            user_text, clean_history, market_summary, latest_valuation, last_error
        )
        fb["total_listings_grounded"] = total_grounded
        fb["done"] = True
        yield fb

    def chat(
        self,
        message: str,
        history: list[Any] | None = None,
        latest_valuation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Send a multi-turn message to the grounded Saudi Real Estate Copilot and return the final reply.
        Uses the exact same fast model chain, 8s timeout, thinking_budget=0, and 1200-token limit.
        """
        final_result: dict[str, Any] = {
            "reply": "",
            "provider": "empty_prompt",
            "fallback_reason": None,
            "total_listings_grounded": 0,
        }
        for chunk in self.stream_chat(
            message=message,
            history=history,
            latest_valuation=latest_valuation,
        ):
            final_result = {
                "reply": chunk["reply"],
                "provider": chunk["provider"],
                "fallback_reason": chunk["fallback_reason"],
                "total_listings_grounded": chunk["total_listings_grounded"],
            }
        return final_result
