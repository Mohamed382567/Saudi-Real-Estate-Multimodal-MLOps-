"""
Saudi Real Estate Multimodal Valuation Studio (Gradio UI).

Three-Tab Bilingual (Arabic + English) Production Studio:
  - Tab 1: تقييم عقار واحد | Single Property Valuation
      * Crisp #FFFFFF high-contrast KPI cards (Estimated Price SAR, ±9.21% Confidence Range, SAR/m²)
      * Executive Bilingual Advisor Report immediately visible (Arabic section strictly RTL-wrapped
        with localized terms: apartment -> شقة, floor -> دور)
      * Updates shared `gr.State` so Tab 3 Copilot can discuss the latest valuation seamlessly
      * Technical breakdown (LightGBM vs. Multimodal NN Plotly chart + 3-Stage CLIP Image Audit table)
        neatly tucked inside collapsed `gr.Accordion(..., open=False)` panels
  - Tab 2: تقييم جماعي عبر ملف | Batch Multimodal Valuation
      * Clear bilingual guardrail notice (500 tabular-only / 30 image-backed / 25 MB max ZIP)
      * Downloadable sample CSV template + hard server-side validation + `.xlsx` / `.csv` download
  - Tab 3: مستشار السوق العقاري الذكي | AI Market Copilot
      * Strictly grounded Structured RAG over live `saudi_real_estate_db.listings` (5-min cache)
      * Multi-turn conversation memory (last 10 turns) + shared Tab 1 valuation `gr.State`
      * Progressive disclosure (everyday user friendly + deep MLOps specs on technical queries)
      * 4 clickable bilingual starter questions
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Disable Gradio startup telemetry ping so offline/sandbox imports never stall
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

# Ensure repo root is on sys.path whether run via `python ui/app.py` or `python -m ui.app`
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
import requests

from src.config_loader import get_isolated_mongodb, load_config
from src.features.vision_extractor import VisionExtractor
from src.inference.batch_processor import (
    CITY_DEFAULT_COORDS,
    MAX_MULTIMODAL_ROWS,
    MAX_TABULAR_ROWS,
    BatchValidationError,
    generate_sample_template_df,
    load_tabular_file_bytes,
    process_batch_dataframe,
)
from src.inference.predictor import HybridPredictor
from src.llm.advisor import GeminiAdvisor, localize_category_ar
from src.llm.copilot import RealEstateCopilot

logger = logging.getLogger(__name__)

CITY_COORDINATES: dict[str, tuple[float, float]] = dict(CITY_DEFAULT_COORDS)

_LOCAL_CACHE: dict[str, Any] = {}
_OUTPUT_TEMP_DIR = Path(tempfile.gettempdir()) / "saudi_real_estate_batch_outputs"
_OUTPUT_TEMP_DIR.mkdir(parents=True, exist_ok=True)


def _ensure_sample_template_csv() -> str:
    template_path = _OUTPUT_TEMP_DIR / "saudi_real_estate_batch_template.csv"
    generate_sample_template_df().to_csv(template_path, index=False, encoding="utf-8-sig")
    return str(template_path)


def _get_local_services() -> dict[str, Any]:
    if "predictor" not in _LOCAL_CACHE:
        from api.main import _ensure_initialized

        shared = _ensure_initialized()
        _LOCAL_CACHE.update(
            {
                "cfg": shared["cfg"],
                "extractor": shared["vision_extractor"],
                "predictor": shared["predictor"],
                "advisor": shared["advisor"],
                "copilot": RealEstateCopilot(cfg=shared["cfg"]),
            }
        )
    return _LOCAL_CACHE


def _get_copilot() -> RealEstateCopilot:
    if "copilot" not in _LOCAL_CACHE:
        cfg = _LOCAL_CACHE.get("cfg") or load_config()
        _LOCAL_CACHE["cfg"] = cfg
        _LOCAL_CACHE["copilot"] = RealEstateCopilot(cfg=cfg)
    return _LOCAL_CACHE["copilot"]


def on_city_change(city: str) -> tuple[float, float]:
    lat, lng = CITY_COORDINATES.get(city, (24.7136, 46.6753))
    return lat, lng


def _build_model_comparison_chart(res: dict[str, Any]) -> go.Figure:
    labels = [
        "LightGBM\n(Tabular)",
        "Multimodal NN\n(Tabular + Vision)",
        "Hybrid Final\n(50/50 Blend)",
    ]
    values = [res["lgbm_price_sar"], res["nn_price_sar"], res["predicted_price_sar"]]
    colors = ["#3b82f6", "#8b5cf6", "#10b981"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=[f"{v:,.0f} SAR" for v in values],
                textposition="outside",
                textfont=dict(color="#FFFFFF"),
            )
        ]
    )
    fig.add_hline(
        y=res["confidence_low_sar"],
        line_dash="dot",
        line_color="#fbbf24",
        annotation_text=f"Low (-9.21%): {res['confidence_low_sar']:,.0f}",
        annotation_font_color="#FFFFFF",
    )
    fig.add_hline(
        y=res["confidence_high_sar"],
        line_dash="dot",
        line_color="#fbbf24",
        annotation_text=f"High (+9.21%): {res['confidence_high_sar']:,.0f}",
        annotation_font_color="#FFFFFF",
    )
    fig.update_layout(
        title="Model Valuation Breakdown (SAR) | مقارنة تقييم النماذج",
        yaxis_title="Price (SAR)",
        template="plotly_dark",
        font=dict(color="#FFFFFF"),
        height=370,
        margin=dict(l=40, r=30, t=55, b=40),
    )
    return fig


def _log_local_single_prediction(cfg: dict[str, Any], res: dict[str, Any]) -> None:
    client = None
    try:
        client, db = get_isolated_mongodb(cfg)
        assert db.name == "saudi_real_estate_db"
        logs_col = db[cfg["mongodb"]["logs_collection"]]
        logs_col.insert_one(
            {
                "event_type": "single_valuation",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "input_features": res["sanitized_features"],
                "predicted_price_sar": res["predicted_price_sar"],
                "lgbm_price_sar": res["lgbm_price_sar"],
                "nn_price_sar": res["nn_price_sar"],
                "confidence_low_sar": res["confidence_low_sar"],
                "confidence_high_sar": res["confidence_high_sar"],
                "price_per_sqm": res["price_per_sqm"],
                "model_version": res["model_version"],
                "image_audit_summary": res["image_audit_summary"],
                "advisor_provider": res["advisor_provider"],
                "origin": "gradio_ui",
            }
        )
    except Exception as exc:
        logger.debug("Skipping UI DB logging (%s)", exc)
    finally:
        if client is not None:
            client.close()


def _render_single_kpi_cards(res: dict[str, Any]) -> str:
    """Render clean, executive single-property KPI cards with crisp #FFFFFF white text."""
    return f"""
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin-bottom:10px;">
      <div style="background:linear-gradient(135deg,#064e3b,#047857);padding:18px;border-radius:12px;color:#FFFFFF !important;border:1px solid #10b981;">
        <div style="font-size:13px;font-weight:500;color:#FFFFFF !important;opacity:0.95;">Estimated Fair Value | القيمة التقديرية</div>
        <div style="font-size:28px;font-weight:800;margin-top:6px;color:#FFFFFF !important;">{res['predicted_price_sar']:,.0f} SAR</div>
      </div>
      <div style="background:#0f172a;padding:18px;border-radius:12px;color:#FFFFFF !important;border:1px solid #f59e0b;">
        <div style="font-size:13px;font-weight:500;color:#FFFFFF !important;opacity:0.95;">Confidence Range (±9.21%) | نطاق الثقة</div>
        <div style="font-size:19px;font-weight:700;margin-top:8px;color:#FFFFFF !important;">
          {res['confidence_low_sar']:,.0f} – {res['confidence_high_sar']:,.0f} SAR
        </div>
      </div>
      <div style="background:#0f172a;padding:18px;border-radius:12px;color:#FFFFFF !important;border:1px solid #38bdf8;">
        <div style="font-size:13px;font-weight:500;color:#FFFFFF !important;opacity:0.95;">Price per Sqm | سعر المتر المربع</div>
        <div style="font-size:24px;font-weight:800;margin-top:6px;color:#FFFFFF !important;">{res['price_per_sqm']:,.0f} SAR/m²</div>
      </div>
    </div>
    """


def _render_copilot_context_badge(latest_valuation: dict[str, Any] | None) -> str:
    """Display whether Tab 3 Copilot is in standalone market mode or linked to a Tab 1 valuation (crisp contrast)."""
    scoped_css = """
    <style>
      #copilot-context-banner,
      #copilot-context-banner div,
      #copilot-context-banner span {
        color: #f8fafc !important;
      }
      #copilot-context-banner strong {
        color: #ffffff !important;
      }
      #copilot-context-banner .banner-accent {
        color: #6ee7b7 !important;
        font-weight: 700 !important;
      }
      #copilot-context-banner .db-pill {
        color: #6ee7b7 !important;
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        padding: 2px 7px !important;
        border-radius: 5px !important;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
        font-size: 12.5px !important;
        font-weight: 600 !important;
      }
    </style>
    """
    if not latest_valuation:
        return (
            scoped_css
            + """
        <div id="copilot-context-banner" style="background:#0f172a;color:#f8fafc !important;padding:12px 16px;border-radius:10px;border:1px solid #334155;margin-bottom:8px;font-size:13.5px;line-height:1.6;">
          <span class="banner-accent">Standalone Market Mode | وضع المستشار العام:</span>
          <span style="color:#f8fafc !important;">Grounded in live <span class="db-pill">saudi_real_estate_db</span> market statistics. Run a valuation in Tab 1 anytime to automatically link your property to this chat.</span>
        </div>
        """
        )

    feats = latest_valuation.get("sanitized_features", {})
    cat_ar = localize_category_ar(feats.get("category"))
    return (
        scoped_css
        + f"""
    <div id="copilot-context-banner" style="background:#064e3b;color:#f8fafc !important;padding:12px 16px;border-radius:10px;border:1px solid #10b981;margin-bottom:8px;font-size:13.5px;line-height:1.6;">
      <span class="banner-accent">Linked to Latest Tab 1 Valuation | مرتبط بآخر تقييم من التبويب الأول:</span>
      <span style="color:#f8fafc !important;">
        {cat_ar} ({feats.get('category')}) · {feats.get('city')} / {feats.get('district')} · {feats.get('built_up_area')} m² →
        <strong style="color:#ffffff !important;">{latest_valuation['predicted_price_sar']:,.0f} SAR</strong>
        ({latest_valuation['price_per_sqm']:,.0f} SAR/m²)
      </span>
    </div>
    """
    )


def run_valuation(
    city: str,
    district: str,
    category: str,
    built_up_area: float,
    bedrooms: float,
    property_age: int,
    lat: float,
    lng: float,
    uploaded_files: list[str] | None,
) -> tuple[str, str, str, go.Figure, str, pd.DataFrame, dict[str, Any], str]:
    file_paths = [Path(f) for f in (uploaded_files or [])[:12] if f]

    api_url = os.getenv("VALUATION_API_URL", "").strip()
    if api_url:
        form_data = {
            "city": city,
            "district": district,
            "category": category,
            "built_up_area": str(built_up_area),
            "bedrooms": str(bedrooms),
            "property_age": str(int(property_age)),
            "lat": str(lat),
            "lng": str(lng),
            "generate_advice": "true",
        }
        files_payload = []
        opened_handles = []
        try:
            for p in file_paths:
                fh = p.open("rb")
                opened_handles.append(fh)
                files_payload.append(("images", (p.name, fh, "application/octet-stream")))
            resp = requests.post(
                f"{api_url.rstrip('/')}/predict",
                data=form_data,
                files=files_payload or None,
                timeout=90,
            )
            resp.raise_for_status()
            res = resp.json()
        finally:
            for fh in opened_handles:
                fh.close()
    else:
        services = _get_local_services()
        payload = {
            "city": city,
            "district": district,
            "category": category,
            "built_up_area": built_up_area,
            "bedrooms": bedrooms,
            "property_age": int(property_age),
            "lat": lat,
            "lng": lng,
        }
        pred = services["predictor"].predict(payload=payload, images=file_paths)
        advice = services["advisor"].generate_report(pred["sanitized_features"], pred)
        res = {
            **pred,
            "advisor_report": advice["report_markdown"],
            "advisor_provider": advice["provider"],
        }
        _log_local_single_prediction(services["cfg"], res)

    kpi_html = _render_single_kpi_cards(res)

    advisor_md = (
        f"*Advisor: `{res.get('advisor_provider', 'advisor')}` | Model: `v{res.get('model_version', '1.0')}`*\n\n"
        + (res.get("advisor_report") or "")
    )

    model_breakdown_html = f"""
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:10px;">
      <div style="background:#0f172a;padding:14px;border-radius:10px;color:#FFFFFF !important;border:1px solid #3b82f6;">
        <div style="font-size:12px;color:#FFFFFF !important;opacity:0.9;">LightGBM (Tabular Only)</div>
        <div style="font-size:20px;font-weight:700;margin-top:4px;color:#FFFFFF !important;">{res['lgbm_price_sar']:,.0f} SAR</div>
      </div>
      <div style="background:#0f172a;padding:14px;border-radius:10px;color:#FFFFFF !important;border:1px solid #8b5cf6;">
        <div style="font-size:12px;color:#FFFFFF !important;opacity:0.9;">Multimodal Dual-Stream NN</div>
        <div style="font-size:20px;font-weight:700;margin-top:4px;color:#FFFFFF !important;">{res['nn_price_sar']:,.0f} SAR</div>
      </div>
    </div>
    """
    chart = _build_model_comparison_chart(res)

    audit = res.get("image_audit_summary", {})
    audit_md = (
        f"**3-Stage Image Audit Summary | ملخص التدقيق البصري للصور** (`CLIP Status: {audit.get('clip_audit_status', 'n/a')}`)\n\n"
        f"- **Submitted Photos**: `{audit.get('total_submitted', 0)}`\n"
        f"- **Duplicates Removed (MD5 + dHash)**: `{audit.get('duplicates_removed', 0)}`\n"
        f"- **Rejected by CLIP (Floor plans / CGI / Flyers, prob ≤ 0.52)**: `{audit.get('clip_rejected', 0)}`\n"
        f"- **Valid Real Photos Used in EfficientNetB0 (max 8)**: `{audit.get('valid_images_used', 0)}`"
    )

    per_img = audit.get("per_image_results", [])
    audit_df = (
        pd.DataFrame(per_img)
        if per_img
        else pd.DataFrame([{"image": "—", "status": "No photos uploaded", "prob_valid": None}])
    )

    # Compact shared session state for Tab 3 Copilot
    shared_state = {
        "predicted_price_sar": res["predicted_price_sar"],
        "lgbm_price_sar": res["lgbm_price_sar"],
        "nn_price_sar": res["nn_price_sar"],
        "confidence_low_sar": res["confidence_low_sar"],
        "confidence_high_sar": res["confidence_high_sar"],
        "confidence_margin_pct": res.get("confidence_margin_pct", 9.21),
        "price_per_sqm": res["price_per_sqm"],
        "model_version": res.get("model_version", "1.0"),
        "sanitized_features": res["sanitized_features"],
        "image_audit_summary": res["image_audit_summary"],
    }
    copilot_badge_html = _render_copilot_context_badge(shared_state)

    return (
        kpi_html,
        advisor_md,
        model_breakdown_html,
        chart,
        audit_md,
        audit_df,
        shared_state,
        copilot_badge_html,
    )


def _render_batch_kpi_cards(summary: dict[str, Any]) -> str:
    return f"""
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px;margin-bottom:10px;">
      <div style="background:linear-gradient(135deg,#064e3b,#047857);padding:16px;border-radius:12px;color:#FFFFFF !important;border:1px solid #10b981;">
        <div style="font-size:12px;color:#FFFFFF !important;opacity:0.95;">Properties Valued | عدد العقارات</div>
        <div style="font-size:26px;font-weight:800;margin-top:4px;color:#FFFFFF !important;">{summary['row_count']}</div>
      </div>
      <div style="background:#0f172a;padding:16px;border-radius:12px;color:#FFFFFF !important;border:1px solid #8b5cf6;">
        <div style="font-size:12px;color:#FFFFFF !important;opacity:0.95;">Multimodal / Tabular-Only</div>
        <div style="font-size:20px;font-weight:700;margin-top:6px;color:#FFFFFF !important;">
          {summary['multimodal_rows']} / {summary['tabular_only_rows']}
        </div>
      </div>
      <div style="background:#0f172a;padding:16px;border-radius:12px;color:#FFFFFF !important;border:1px solid #38bdf8;">
        <div style="font-size:12px;color:#FFFFFF !important;opacity:0.95;">Mean Valuation | متوسط القيمة</div>
        <div style="font-size:20px;font-weight:700;margin-top:6px;color:#FFFFFF !important;">{summary['mean_price_sar']:,.0f} SAR</div>
      </div>
      <div style="background:#0f172a;padding:16px;border-radius:12px;color:#FFFFFF !important;border:1px solid #f59e0b;">
        <div style="font-size:12px;color:#FFFFFF !important;opacity:0.95;">Median Valuation | الوسيط</div>
        <div style="font-size:20px;font-weight:700;margin-top:6px;color:#FFFFFF !important;">{summary['median_price_sar']:,.0f} SAR</div>
      </div>
      <div style="background:#0f172a;padding:16px;border-radius:12px;color:#FFFFFF !important;border:1px solid #10b981;">
        <div style="font-size:12px;color:#FFFFFF !important;opacity:0.95;">Avg Price/m² | متوسط سعر المتر</div>
        <div style="font-size:20px;font-weight:700;margin-top:6px;color:#FFFFFF !important;">{summary['mean_price_per_sqm']:,.0f} SAR/m²</div>
      </div>
    </div>
    """


def _render_error_banner(message: str) -> str:
    return f"""
    <div style="background:#7f1d1d;color:#FFFFFF !important;padding:14px 16px;border-radius:10px;border:1px solid #ef4444;font-size:14px;line-height:1.6;">
      <strong style="color:#FFFFFF !important;">Validation / Guardrail Alert | تنبيه التحقق:</strong><br/>
      <span style="color:#FFFFFF !important;">{message}</span>
    </div>
    """


def run_batch_valuation(
    tabular_file: str | None,
    images_zip_file: str | None,
    export_format: str,
) -> tuple[str, pd.DataFrame, str | None]:
    if not tabular_file:
        return (
            _render_error_banner(
                "Please upload a `.csv` or `.xlsx` file first. | يرجى رفع ملف CSV أو Excel أولاً."
            ),
            pd.DataFrame(),
            None,
        )

    tab_path = Path(tabular_file)
    try:
        df = load_tabular_file_bytes(tab_path.read_bytes(), tab_path.name)
        services = _get_local_services()
        result_df, summary = process_batch_dataframe(
            df=df,
            predictor=services["predictor"],
            zip_source=Path(images_zip_file) if images_zip_file else None,
            origin="gradio_batch",
            log_to_db=True,
        )
    except BatchValidationError as exc:
        return _render_error_banner(str(exc)), pd.DataFrame(), None
    except Exception as exc:
        logger.exception("Batch valuation UI error")
        return _render_error_banner(f"Unexpected processing error: {exc}"), pd.DataFrame(), None

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    if export_format == "CSV (.csv)":
        out_path = _OUTPUT_TEMP_DIR / f"saudi_real_estate_valuations_{ts}.csv"
        result_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    else:
        out_path = _OUTPUT_TEMP_DIR / f"saudi_real_estate_valuations_{ts}.xlsx"
        result_df.to_excel(out_path, index=False, engine="openpyxl")

    return _render_batch_kpi_cards(summary), result_df, str(out_path)


def run_copilot_chat(
    user_message: str,
    chat_history: list[dict[str, Any]] | None,
    latest_valuation: dict[str, Any] | None,
):
    """Stream incremental Copilot tokens into Gradio Chatbot so the first words appear within ~1s."""
    history = list(chat_history or [])
    text = (user_message or "").strip()
    if not text:
        yield "", history
        return

    prior_history = list(history)
    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": "..."})
    yield "", history

    copilot = _get_copilot()
    for chunk in copilot.stream_chat(
        message=text,
        history=prior_history,
        latest_valuation=latest_valuation,
    ):
        history[-1] = {"role": "assistant", "content": chunk["reply"]}
        yield "", history


BATCH_GUARDRAIL_NOTICE_HTML = f"""
<style>
  #batch-guardrail-banner,
  #batch-guardrail-banner div,
  #batch-guardrail-banner p,
  #batch-guardrail-banner ul,
  #batch-guardrail-banner li,
  #batch-guardrail-banner span {{
    color: #E2E8F0 !important;
  }}
  #batch-guardrail-banner strong {{
    color: #FFFFFF !important;
  }}
  #batch-guardrail-banner .guardrail-title-en {{
    color: #34D399 !important;
  }}
  #batch-guardrail-banner .guardrail-title-ar {{
    color: #FBBF24 !important;
  }}
  #batch-guardrail-banner code {{
    color: #A7F3D0 !important;
    background: #1E293B !important;
    padding: 2px 6px !important;
    border-radius: 4px !important;
    font-weight: 600 !important;
  }}
</style>
<div id="batch-guardrail-banner" style="background:#0F172A;color:#FFFFFF !important;padding:18px 20px;border-radius:12px;border:1px solid #334155;margin-bottom:12px;">
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px;">
    <div style="color:#E2E8F0 !important;line-height:1.75;">
      <p class="guardrail-title-en" style="font-size:15px;font-weight:700;color:#34D399 !important;margin:0 0 8px 0;">
        Batch Valuation Usage &amp; Resource Guardrails
      </p>
      <ul style="margin:0;padding-left:18px;font-size:13.5px;color:#E2E8F0 !important;">
        <li style="margin-bottom:6px;color:#E2E8F0 !important;"><strong style="color:#FFFFFF !important;">Tabular-Only Batch (no images):</strong> Up to <strong style="color:#FFFFFF !important;">{MAX_TABULAR_ROWS} properties</strong> per CSV/Excel file (fast ~2–3s execution).</li>
        <li style="margin-bottom:6px;color:#E2E8F0 !important;"><strong style="color:#FFFFFF !important;">Multimodal Batch (two image options supported):</strong>
          <span style="color:#E2E8F0 !important;">Provide either <code>image_files</code> referencing photos inside an optional <code>.zip</code> archive (max <strong style="color:#FFFFFF !important;">25 MB</strong>), OR direct HTTP(S) links in the <code>image_urls</code> column of your CSV/Excel (no <code>.zip</code> required).</span>
        </li>
        <li style="margin-bottom:6px;color:#E2E8F0 !important;"><strong style="color:#FFFFFF !important;">Multimodal Cap:</strong> Strictly capped at <strong style="color:#FFFFFF !important;">{MAX_MULTIMODAL_ROWS} image-backed properties</strong> per batch (max <strong style="color:#FFFFFF !important;">8 valid photos/property</strong> after MD5/dHash + CLIP &gt; 0.52 auditing) to protect 512 MB cloud RAM and prevent timeouts.</li>
        <li style="color:#E2E8F0 !important;"><strong style="color:#FFFFFF !important;">Mixed Files Supported:</strong> Rows with images run the full Multimodal pipeline; rows without images automatically use fast Tabular-Only valuation.</li>
      </ul>
    </div>
    <div dir="rtl" style="text-align:right;color:#E2E8F0 !important;line-height:1.85;">
      <p class="guardrail-title-ar" style="font-size:15px;font-weight:700;color:#FBBF24 !important;margin:0 0 8px 0;">
        إرشادات وحدود التقييم الجماعي
      </p>
      <ul style="margin:0;padding-right:18px;font-size:13.5px;color:#E2E8F0 !important;">
        <li style="margin-bottom:6px;color:#E2E8F0 !important;"><strong style="color:#FFFFFF !important;">التقييم الجدولي فقط (بدون صور):</strong> حتى <strong style="color:#FFFFFF !important;">{MAX_TABULAR_ROWS} عقار</strong> في ملف CSV أو Excel واحد (تنفيذ سريع خلال ثوانٍ).</li>
        <li style="margin-bottom:6px;color:#E2E8F0 !important;"><strong style="color:#FFFFFF !important;">التقييم متعدد الوسائط (خياران لإدراج الصور):</strong>
          <span style="color:#E2E8F0 !important;">استخدم عمود <code>image_files</code> مع رفع ملف صور مضغوط <code>.zip</code> (بحد أقصى <strong style="color:#FFFFFF !important;">25 ميجابايت</strong>)، أو ضع روابط الصور مباشرة في عمود <code>image_urls</code> داخل ملف CSV/Excel بدون الحاجة لملف <code>.zip</code>.</span>
        </li>
        <li style="margin-bottom:6px;color:#E2E8F0 !important;"><strong style="color:#FFFFFF !important;">الحد الأقصى للصور:</strong> الحد الصارم هو <strong style="color:#FFFFFF !important;">{MAX_MULTIMODAL_ROWS} عقاراً بصور</strong> في الدفعة الواحدة (بحد أقصى <strong style="color:#FFFFFF !important;">8 صور صالحة لكل عقار</strong> بعد تدقيق CLIP) لحماية ذاكرة الخادم ومنع انتهاء المهلة.</li>
        <li style="color:#E2E8F0 !important;"><strong style="color:#FFFFFF !important;">الملفات المختلطة مدعومة تلقائياً:</strong> العقارات المزودة بصور تُقيّم متعدد الوسائط والبقية تُقيّم سريعاً بالبيانات الجدولية.</li>
      </ul>
    </div>
  </div>
</div>
"""

COPILOT_STARTER_QUESTIONS: list[list[str]] = [
    ["ما هذا الموقع وماذا يفعل؟ / What is this platform and how does it work?"],
    ["قارن لي متوسط سعر المتر للشقق بين الرياض وجدة والمدينة المنورة بناءً على بياناتكم؟"],
    ["كيف أستخدم نتيجة التقييم الأخيرة في التفاوض على السعر وهل التقدير عادل؟ / How can I use my latest Tab 1 valuation to negotiate the price?"],
    ["How does the hybrid AI architecture (LightGBM + Dual-Stream NN + CLIP + EfficientNetB0) work under the hood?"],
]


def build_interface() -> gr.Blocks:
    sample_template_path = _ensure_sample_template_csv()

    with gr.Blocks(
        title="Saudi Real Estate Multimodal Valuation Studio | استوديو تقييم العقار السعودي",
        theme=gr.themes.Soft(primary_hue="emerald", neutral_hue="slate"),
    ) as demo:
        # Shared session state linking Tab 1's most recent valuation into Tab 3 Copilot
        latest_valuation_state = gr.State(value=None)

        gr.Markdown(
            """
            # Saudi Real Estate Multimodal Valuation Studio | استوديو التقييم العقاري الذكي
            تقييم عقاري ذكي بدمج التعلم الآلي والتعلم العميق (ML & DL) · تدقيق بصري تلقائي للصور · مستشار سوق مدعوم بـ AI | Multimodal AI Property Valuation (ML + DL Vision) · Automated Photo Verification · AI Market Copilot
            """
        )

        with gr.Tabs():
            # ==================== TAB 1: SINGLE PROPERTY ====================
            with gr.Tab("تقييم عقار | Single Valuation"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Property Details | بيانات العقار")
                        city = gr.Dropdown(
                            choices=list(CITY_COORDINATES.keys()),
                            value="الرياض",
                            allow_custom_value=True,
                            label="City | المدينة",
                        )
                        district = gr.Textbox(
                            value="النرجس",
                            label="District | الحي",
                            placeholder="e.g., النرجس, السلامة, الملقا",
                        )
                        category = gr.Radio(
                            choices=[("Apartment | شقة", "apartment"), ("Floor | دور", "floor")],
                            value="apartment",
                            label="Property Category | نوع العقار",
                        )
                        with gr.Row():
                            built_up_area = gr.Number(
                                value=165.0,
                                minimum=25.0,
                                maximum=800.0,
                                label="Built-up Area (m²) | المساحة",
                            )
                            bedrooms = gr.Slider(
                                minimum=1, maximum=8, step=1, value=4, label="Bedrooms | غرف النوم"
                            )
                        with gr.Row():
                            property_age = gr.Slider(
                                minimum=0,
                                maximum=30,
                                step=1,
                                value=0,
                                label="Age (Years) | عمر العقار",
                            )
                        with gr.Row():
                            lat = gr.Number(value=24.8306, label="Latitude | خط العرض")
                            lng = gr.Number(value=46.6380, label="Longitude | خط الطول")

                        uploaded_images = gr.File(
                            label="Upload Property Photos (up to 12) | ارفع صور العقار (حتى 12 صورة)",
                            file_count="multiple",
                            file_types=[
                                ".jpg",
                                ".jpeg",
                                ".png",
                                ".webp",
                                ".bmp",
                                ".heic",
                                ".avif",
                            ],
                        )
                        predict_btn = gr.Button(
                            "Estimate Fair Market Value | احسب القيمة التقديرية",
                            variant="primary",
                            size="lg",
                        )

                        gr.Examples(
                            label="Quick Examples | أمثلة سريعة",
                            examples=[
                                ["الرياض", "النرجس", "apartment", 165.0, 4, 0, 24.8306, 46.6380],
                                ["جدة", "السلامة", "apartment", 145.0, 4, 2, 21.5928, 39.1577],
                                ["الرياض", "الملقا", "floor", 240.0, 5, 1, 24.8050, 46.6050],
                                ["الخبر", "الحمراء", "apartment", 180.0, 3, 0, 26.2172, 50.1971],
                            ],
                            inputs=[
                                city,
                                district,
                                category,
                                built_up_area,
                                bedrooms,
                                property_age,
                                lat,
                                lng,
                            ],
                        )

                    with gr.Column(scale=2):
                        # Executive Primary View (clean & uncluttered)
                        kpi_output = gr.HTML(label="Valuation Summary")
                        advisor_output = gr.Markdown(
                            label="Bilingual Valuation Report | التقرير العقاري التقديري"
                        )

                        # Technical Details (collapsed by default for clean UX)
                        with gr.Accordion(
                            "Model Valuation Breakdown (LightGBM vs. Multimodal NN) | تفاصيل مقارنة النماذج",
                            open=False,
                        ):
                            model_breakdown_html = gr.HTML()
                            chart_output = gr.Plot(label="Model Breakdown")

                        with gr.Accordion(
                            "3-Stage CLIP Image Audit Report | تقرير التدقيق البصري للصور",
                            open=False,
                        ):
                            audit_summary_md = gr.Markdown()
                            audit_table = gr.Dataframe(
                                headers=["image", "status", "prob_valid"],
                                interactive=False,
                            )

                city.change(fn=on_city_change, inputs=[city], outputs=[lat, lng])

            # ==================== TAB 2: GUARDRAILED BATCH VALUATION ====================
            with gr.Tab("تقييم جماعي | Batch CSV"):
                gr.HTML(BATCH_GUARDRAIL_NOTICE_HTML)

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 1. Download Template | تحميل النموذج القياسي")
                        gr.File(
                            value=sample_template_path,
                            label="Sample CSV Template (city, district, category, built_up_area, bedrooms, property_age, lat, lng, image_files, image_urls)",
                            interactive=False,
                        )
                        gr.Markdown("### 2. Upload Batch Files | رفع ملفات الدفعة")
                        batch_tabular_file = gr.File(
                            label="Property Spreadsheet (.csv or .xlsx) | ملف العقارات",
                            file_count="single",
                            file_types=[".csv", ".xlsx", ".xls"],
                        )
                        batch_zip_file = gr.File(
                            label="Optional Images Archive (.zip, max 25 MB) | ملف الصور المضغوط (اختياري)",
                            file_count="single",
                            file_types=[".zip"],
                        )
                        export_format = gr.Radio(
                            choices=["Excel (.xlsx)", "CSV (.csv)"],
                            value="Excel (.xlsx)",
                            label="Download Format | صيغة ملف النتائج",
                        )
                        batch_run_btn = gr.Button(
                            "Run Batch Valuation | تشغيل التقييم الجماعي",
                            variant="primary",
                            size="lg",
                        )

                    with gr.Column(scale=2):
                        batch_status_kpi = gr.HTML(label="Batch Summary")
                        batch_download_file = gr.File(
                            label="Download Valued Results (.xlsx / .csv) | تحميل ملف التقييمات",
                            interactive=False,
                        )
                        batch_results_table = gr.Dataframe(
                            label="Batch Valuation Preview | معاينة نتائج التقييم الجماعي",
                            interactive=False,
                        )

                batch_run_btn.click(
                    fn=run_batch_valuation,
                    inputs=[batch_tabular_file, batch_zip_file, export_format],
                    outputs=[batch_status_kpi, batch_results_table, batch_download_file],
                )

            # ==================== TAB 3: STANDALONE AI MARKET COPILOT ====================
            with gr.Tab("المستشار الذكي | AI Copilot"):
                copilot_context_badge = gr.HTML(value=_render_copilot_context_badge(None))

                chatbot = gr.Chatbot(
                    label="AI Market Copilot | مستشار السوق العقاري الذكي",
                    type="messages",
                    height=460,
                    placeholder=(
                        "**اسألني بالعربية أو الإنجليزية عن أسعار الشقق والأدوار في المدن المدعومة، أو ناقش تقييمك الأخير، أو اسأل عن كيفية عمل نماذج الذكاء الاصطناعي.**\n\n"
                        "Ask in Arabic or English about verified Saudi apartment & floor market statistics, negotiate around your Tab 1 valuation, or explore the hybrid AI architecture."
                    ),
                )

                with gr.Row():
                    copilot_input = gr.Textbox(
                        placeholder="اكتب سؤالك هنا... | Ask about Saudi city prices, your valuation, or how the AI works...",
                        show_label=False,
                        scale=5,
                    )
                    copilot_send_btn = gr.Button("Send | إرسال", variant="primary", scale=1)
                    copilot_clear_btn = gr.Button("Clear | مسح", variant="secondary", scale=1)

                gr.Examples(
                    label="Starter Questions | أسئلة مقترحة",
                    examples=COPILOT_STARTER_QUESTIONS,
                    inputs=[copilot_input],
                )

                copilot_send_btn.click(
                    fn=run_copilot_chat,
                    inputs=[copilot_input, chatbot, latest_valuation_state],
                    outputs=[copilot_input, chatbot],
                )
                copilot_input.submit(
                    fn=run_copilot_chat,
                    inputs=[copilot_input, chatbot, latest_valuation_state],
                    outputs=[copilot_input, chatbot],
                )
                copilot_clear_btn.click(
                    fn=lambda: ("", []),
                    inputs=[],
                    outputs=[copilot_input, chatbot],
                )

        # Wire Tab 1 button after Tab 3 badge exists so shared state + badge update atomically
        predict_btn.click(
            fn=run_valuation,
            inputs=[
                city,
                district,
                category,
                built_up_area,
                bedrooms,
                property_age,
                lat,
                lng,
                uploaded_images,
            ],
            outputs=[
                kpi_output,
                advisor_output,
                model_breakdown_html,
                chart_output,
                audit_summary_md,
                audit_table,
                latest_valuation_state,
                copilot_context_badge,
            ],
        )

    return demo


if __name__ == "__main__":
    app = build_interface()
    app.launch(
        server_name=os.getenv("GRADIO_HOST", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_PORT", "7860")),
        theme=gr.themes.Soft(primary_hue="emerald", neutral_hue="slate"),
    )
