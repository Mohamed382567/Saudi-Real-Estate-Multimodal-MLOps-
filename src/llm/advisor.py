"""
Bilingual (Arabic + English) Real Estate Valuation Advisor powered by Gemini Flash.

Features:
  - Resilient Gemini Flash failover chain with strict 12s per-model timeout (`HttpOptions(timeout=12000)`)
  - Clean Unicode `±` formatting (strips any raw LaTeX `$\\pm...$`)
  - Transparent city data-density notice for lower-sample cities vs. data-rich hubs (Riyadh/Jeddah)
  - Proper Arabic localization (`apartment` -> `شقة`, `floor` -> `دور`, `villa` -> `فيلا`)
  - Dedicated RTL wrapper `<div dir="rtl" style="text-align: right; line-height: 1.8;">` for the Arabic report
  - Clean deterministic rule-based bilingual fallback if the API is unavailable
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from src.config_loader import load_env
from src.llm.copilot import clean_latex_unicode, get_city_sample_info

logger = logging.getLogger(__name__)

ARABIC_SECTION_DELIMITER = "===ARABIC_REPORT==="
REQUEST_TIMEOUT_MS = 12000  # 12s per Flash model attempt

CATEGORY_ARABIC_MAP: dict[str, str] = {
    "apartment": "شقة",
    "floor": "دور",
    "villa": "فيلا",
}


def localize_category_ar(category: Any) -> str:
    """Map raw English property category names to natural Arabic terms."""
    key = str(category or "apartment").strip().lower()
    return CATEGORY_ARABIC_MAP.get(key, str(category or "عقار سكني"))


def _sanitize_arabic_text(arabic_md: str) -> str:
    """Replace any stray raw English property types and LaTeX artifacts inside the Arabic report."""
    cleaned = clean_latex_unicode(arabic_md)
    cleaned = re.sub(r"\bapartments?\b", "شقة", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bfloors?\b", "دور", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bvillas?\b", "فيلا", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def format_bilingual_report(english_md: str, arabic_md: str) -> str:
    """Combine English (LTR) and Arabic (strictly RTL-wrapped) sections cleanly for Markdown/HTML rendering."""
    en_clean = clean_latex_unicode(english_md).strip()
    ar_clean = _sanitize_arabic_text(arabic_md)
    return (
        f"{en_clean}\n\n"
        "---\n\n"
        '<div dir="rtl" style="text-align: right; line-height: 1.8;">\n\n'
        f"{ar_clean}\n\n"
        "</div>"
    )


class GeminiAdvisor:
    """Generates structured bilingual (Arabic + English) real estate valuation reports."""

    DEFAULT_MODEL_CHAIN: tuple[str, ...] = (
        "gemini-3.6-flash",
        "gemini-2.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-2.0-flash",
    )

    def __init__(
        self,
        model_name: str | None = None,
        timeout_ms: int = REQUEST_TIMEOUT_MS,
    ) -> None:
        load_env()
        env_model = os.getenv("GEMINI_MODEL", "").strip()
        self.model_name = model_name or env_model or self.DEFAULT_MODEL_CHAIN[0]
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.timeout_ms = int(timeout_ms)

    def _build_prompt(
        self,
        features: dict[str, Any],
        prediction: dict[str, Any],
        city_sample_info: dict[str, Any],
    ) -> str:
        pred_sar = prediction["predicted_price_sar"]
        low_sar = prediction["confidence_low_sar"]
        high_sar = prediction["confidence_high_sar"]
        lgbm_sar = prediction["lgbm_price_sar"]
        nn_sar = prediction["nn_price_sar"]
        sqm_price = prediction["price_per_sqm"]
        audit = prediction.get("image_audit_summary", {})
        cat_en = str(features.get("category", "apartment"))
        cat_ar = localize_category_ar(cat_en)

        model_gap_pct = abs(lgbm_sar - nn_sar) / max(pred_sar, 1.0) * 100.0
        city_n = city_sample_info.get("listing_count", 0)
        riyadh_n = city_sample_info.get("riyadh_count", 381)
        jeddah_n = city_sample_info.get("jeddah_count", 306)
        is_low_sample = bool(city_sample_info.get("is_low_sample", False))

        density_instruction = (
            f"- IMPORTANT DATA-DENSITY NOTE: `{features.get('city')}` has only **{city_n}** validated listings in our dataset "
            f"compared to data-rich hubs like Riyadh ({riyadh_n}) and Jeddah ({jeddah_n}). "
            "You MUST include a clear, transparent note in BOTH English and Arabic mentioning this exact sample count and noting that the estimate is more indicative."
            if is_low_sample
            else f"- City Dataset Coverage: `{features.get('city')}` has **{city_n}** validated listings in our dataset (solid market coverage)."
        )

        return f"""You are a senior Saudi real estate valuation advisor (مثمّن عقاري معتمد في السوق السعودي).
Write a concise, executive bilingual valuation report based STRICTLY on these verified model outputs. Do not fabricate market statistics.

Property Profile:
- Category (EN / AR): {cat_en} / {cat_ar}
- City / District: {features.get('city')} / {features.get('district')}
- Built-up Area: {features.get('built_up_area')} sqm
- Bedrooms: {features.get('bedrooms')}
- Property Age: {features.get('property_age')} years
- Coordinates: ({float(features.get('lat', 0.0)):.4f}, {float(features.get('lng', 0.0)):.4f})
{density_instruction}

Model Valuation Outputs (5-Fold Hybrid Ensemble: 50% LightGBM + 50% Multimodal Dual-Stream NN):
- Final Predicted Valuation: {pred_sar:,.0f} SAR
- Confidence Interval (±9.21%): {low_sar:,.0f} SAR – {high_sar:,.0f} SAR
- Implied Price per Sqm: {sqm_price:,.0f} SAR/m²
- LightGBM (Tabular) Estimate: {lgbm_sar:,.0f} SAR
- Multimodal NN (Tabular + Vision) Estimate: {nn_sar:,.0f} SAR
- Cross-Model Spread: {model_gap_pct:.1f}%

Image Auditing Summary (MD5/dHash Deduplication + CLIP > 0.52 + EfficientNetB0):
- Submitted: {audit.get('total_submitted', 0)}
- Duplicates Removed: {audit.get('duplicates_removed', 0)}
- Rejected by CLIP (floor plans / CGI / flyers): {audit.get('clip_rejected', 0)}
- Valid Real Photos Used (max 8): {audit.get('valid_images_used', 0)}

OUTPUT FORMAT RULES (STRICT):
1. NEVER use LaTeX syntax such as `$\\pm 9.21\\%$` or `\\pm`. Always write clean plain Unicode `±` (e.g., `±9.21%`).
2. First write the **English** report starting with `### English Valuation Report` with concise bullets covering:
   - Valuation Summary & Fair Price Range (SAR and SAR/m²)
   - Model Agreement Insight (LightGBM vs. Multimodal NN)
   - Visual Audit & Photo Quality Assessment
   - Property Strengths, Data-Density Transparency (if lower-sample city), & Practical Pricing Advice
3. On its own line, output the exact separator: `{ARABIC_SECTION_DELIMITER}`
4. Immediately after the separator, write the **Arabic** report starting with `### التقرير العقاري التقديري (العربية)` covering the exact same points in fluent Saudi real estate Arabic.
   - IMPORTANT: Inside the Arabic section, ALWAYS use `{cat_ar}` (NEVER raw English words like `apartment` or `floor`) and write cleanly for Right-to-Left reading.
   - Do NOT add HTML tags yourself; plain Markdown only.
"""

    def _split_and_wrap_gemini_output(self, raw_text: str) -> str:
        """Split Gemini output into English + Arabic sections, strip LaTeX, and wrap Arabic strictly in RTL div."""
        text = clean_latex_unicode(raw_text).strip()
        if ARABIC_SECTION_DELIMITER in text:
            en_part, ar_part = text.split(ARABIC_SECTION_DELIMITER, 1)
            return format_bilingual_report(en_part, ar_part)

        # Fallback split if model omitted delimiter but included an Arabic heading
        ar_heading_match = re.search(r"(^|\n)(#{1,4}\s*.*[\u0600-\u06FF].*)", text)
        if ar_heading_match:
            split_idx = ar_heading_match.start(2)
            en_part = text[:split_idx].strip()
            ar_part = text[split_idx:].strip()
            return format_bilingual_report(en_part, ar_part)

        return text

    def _rule_based_fallback(
        self,
        features: dict[str, Any],
        prediction: dict[str, Any],
        city_sample_info: dict[str, Any],
        reason: str = "fallback",
    ) -> dict[str, Any]:
        pred_sar = prediction["predicted_price_sar"]
        low_sar = prediction["confidence_low_sar"]
        high_sar = prediction["confidence_high_sar"]
        lgbm_sar = prediction["lgbm_price_sar"]
        nn_sar = prediction["nn_price_sar"]
        sqm_price = prediction["price_per_sqm"]
        audit = prediction.get("image_audit_summary", {})
        cat_en = str(features.get("category", "apartment"))
        cat_ar = localize_category_ar(cat_en)

        gap_pct = abs(lgbm_sar - nn_sar) / max(pred_sar, 1.0) * 100.0
        if gap_pct <= 7.0:
            agreement_en = f"Strong model consensus ({gap_pct:.1f}% spread between LightGBM and Multimodal NN)."
            agreement_ar = f"توافق قوي بين النماذج (فارق {gap_pct:.1f}% فقط بين نموذج البيانات الجدولية والنموذج متعدد الوسائط)."
        elif gap_pct <= 15.0:
            agreement_en = f"Moderate divergence ({gap_pct:.1f}% spread); visual finishes and spatial context meaningfully influence the multimodal estimate."
            agreement_ar = f"تباين متوسط ({gap_pct:.1f}%)، مما يشير إلى تأثير واضح لمستوى التشطيب والصور والسياق المكاني في التقييم."
        else:
            agreement_en = f"Wide model spread ({gap_pct:.1f}%); consider verifying listing finishes, exact district boundaries, and comparable sales."
            agreement_ar = f"فارق ملحوظ بين النماذج ({gap_pct:.1f}%)؛ يُنصح بمراجعة جودة التشطيب وحدود الحي والصفقات المماثلة."

        submitted = audit.get("total_submitted", 0)
        used = audit.get("valid_images_used", 0)
        dups = audit.get("duplicates_removed", 0)
        rejected = audit.get("clip_rejected", 0)

        if used > 0:
            img_en = (
                f"{used} verified real property photo(s) contributed to visual scoring "
                f"(submitted: {submitted}, duplicates removed: {dups}, filtered out as floor plans/flyers: {rejected})."
            )
            img_ar = (
                f"تم استخدام {used} صورة حقيقية موثّقة في التقييم البصري "
                f"(المرفوعة: {submitted}، المكررة المحذوفة: {dups}، المستبعدة كمخططات أو إعلانات: {rejected})."
            )
        else:
            img_en = (
                f"No verified real photos passed visual auditing (submitted: {submitted}, "
                f"duplicates: {dups}, filtered out: {rejected}); valuation relies primarily on tabular and geospatial signals."
            )
            img_ar = (
                f"لم تتوفر صور حقيقية مقبولة بعد التدقيق البصري (المرفوعة: {submitted}، "
                f"المكررة: {dups}، المستبعدة: {rejected})؛ يعتمد التقييم أساساً على البيانات الجدولية والموقع الجغرافي."
            )

        age = int(features.get("property_age", 0))
        strength_en = (
            "Brand-new / modern construction (0–2 years) enhances buyer liquidity."
            if age <= 2
            else f"Established property ({age} years old) — interior condition and upkeep are key pricing levers."
        )
        strength_ar = (
            "حداثة العقار (0–2 سنة) تعزز جاذبيته وسيولته في السوق."
            if age <= 2
            else f"عمر العقار ({age} سنوات) يجعل جودة الصيانة والتشطيب عاملاً محورياً في التفاوض."
        )

        # Data-density transparency line for lower-sample cities
        city_n = city_sample_info.get("listing_count", 0)
        riyadh_n = city_sample_info.get("riyadh_count", 381)
        jeddah_n = city_sample_info.get("jeddah_count", 306)
        density_en = ""
        density_ar = ""
        if city_sample_info.get("is_low_sample"):
            density_en = (
                f"\n- **Data Coverage Note**: `{features.get('city')}` currently has **{city_n}** validated listings in our database "
                f"(compared to Riyadh's {riyadh_n} and Jeddah's {jeddah_n}), so this estimate should be treated as indicative alongside local comps."
            )
            density_ar = (
                f"\n- **شفافية حجم البيانات**: تتوفر حالياً **{city_n}** عينة موثّقة فقط لمدينة {features.get('city')} في قاعدة البيانات "
                f"(مقارنة بـ {riyadh_n} في الرياض و{jeddah_n} في جدة)، لذا يُنصح باعتبار هذا التقدير استرشادياً ومقارنته بعروض السوق المحلية."
            )

        en_md = (
            "### English Valuation Report\n"
            f"- **Estimated Fair Value**: **{pred_sar:,.0f} SAR** (Confidence Band ±9.21%: **{low_sar:,.0f} – {high_sar:,.0f} SAR**)\n"
            f"- **Unit Rate**: **{sqm_price:,.0f} SAR/m²** for a {features.get('built_up_area')} m² "
            f"{cat_en} ({int(features.get('bedrooms', 0))} bedrooms) in {features.get('city')} — {features.get('district')}\n"
            f"- **Model Agreement**: LightGBM = {lgbm_sar:,.0f} SAR | Multimodal NN = {nn_sar:,.0f} SAR. {agreement_en}\n"
            f"- **Image Audit**: {img_en}\n"
            f"- **Key Insight**: {strength_en}"
            f"{density_en}"
        )

        ar_md = (
            "### التقرير العقاري التقديري (العربية)\n"
            f"- **القيمة التقديرية العادلة**: **{pred_sar:,.0f} ريال سعودي** (نطاق الثقة ±9.21%: **{low_sar:,.0f} – {high_sar:,.0f} ريال**)\n"
            f"- **سعر المتر المربع**: **{sqm_price:,.0f} ريال/م²** لعقار من نوع **{cat_ar}** بمساحة {features.get('built_up_area')} م² "
            f"({int(features.get('bedrooms', 0))} غرف نوم) في مدينة {features.get('city')} — حي {features.get('district')}\n"
            f"- **توافق النماذج**: نموذج البيانات الجدولية = {lgbm_sar:,.0f} ريال | النموذج متعدد الوسائط = {nn_sar:,.0f} ريال. {agreement_ar}\n"
            f"- **تدقيق الصور**: {img_ar}\n"
            f"- **أبرز الملاحظات**: {strength_ar}"
            f"{density_ar}"
        )

        return {
            "report_markdown": format_bilingual_report(en_md, ar_md),
            "provider": "rule_based_fallback",
            "fallback_reason": reason,
        }

    def generate_report(
        self,
        features: dict[str, Any],
        prediction: dict[str, Any],
    ) -> dict[str, Any]:
        """Generate a bilingual valuation report using Gemini Flash (12s per-model timeout), with rule-based fallback."""
        city_sample_info = get_city_sample_info(str(features.get("city", "")))

        if not self.api_key:
            return self._rule_based_fallback(
                features, prediction, city_sample_info, reason="GEMINI_API_KEY not configured"
            )

        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=self.api_key,
            http_options=types.HttpOptions(timeout=self.timeout_ms),
        )
        prompt = self._build_prompt(features, prediction, city_sample_info)

        candidate_models = list(dict.fromkeys([self.model_name, *self.DEFAULT_MODEL_CHAIN]))
        last_error: str = "unknown error"

        for candidate in candidate_models:
            try:
                response = client.models.generate_content(
                    model=candidate,
                    contents=prompt,
                )
                text = getattr(response, "text", None)
                if not text or not text.strip():
                    raise ValueError(f"Empty response received from Gemini model '{candidate}'")

                return {
                    "report_markdown": self._split_and_wrap_gemini_output(text),
                    "provider": candidate,
                    "fallback_reason": None,
                }
            except Exception as exc:
                last_error = str(exc)
                logger.warning("Gemini model '%s' failed (%s); trying next fallback.", candidate, exc)

        return self._rule_based_fallback(
            features, prediction, city_sample_info, reason=last_error
        )
