"""
Smoke tests for Milestone 2 (Modular Pipelines, VisionExtractor, HybridPredictor, Advisor).

Verifies:
  1. Tabular cleaner & single-listing sanitizer (`src/features/cleaner.py`)
  2. 3-Stage VisionExtractor (`src/features/vision_extractor.py`):
     - Exact MD5 + perceptual dHash deduplication
     - Binary zero-shot CLIP auditing (`prob_valid <= 0.52` rejects synthetic/floorplan flyer)
     - EfficientNetB0 `(1280,) float32` output shape & zero-vector fallback
  3. 5-Fold HybridPredictor (`src/inference/predictor.py`):
     - Loads all 5 folds cleanly
     - Produces realistic SAR valuations on a sample Riyadh listing both with and without images
  4. GeminiAdvisor fallback (`src/llm/advisor.py`)
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from src.features.cleaner import clean_listings_dataframe, prepare_single_listing
from src.features.vision_extractor import VisionExtractor
from src.inference.batch_processor import (
    MAX_MULTIMODAL_ROWS,
    MAX_TABULAR_ROWS,
    MAX_ZIP_BYTES,
    BatchValidationError,
    generate_sample_template_df,
    process_batch_dataframe,
    validate_batch_inputs,
)
from src.inference.predictor import HybridPredictor
from src.llm.advisor import GeminiAdvisor


def _make_synthetic_floorplan_flyer_bytes() -> bytes:
    """
    Create a clearly synthetic 2D architectural blueprint / floorplan graphic
    (grid lines, room boxes, dimension labels) designed to be rejected by the
    binary CLIP real-photo vs. floorplan/flyer auditor (`prob_valid <= 0.52`).
    """
    img = Image.new("RGB", (400, 400), color=(15, 55, 130))
    draw = ImageDraw.Draw(img)
    for x in range(0, 400, 20):
        draw.line([x, 0, x, 400], fill=(40, 90, 170), width=1)
    for y in range(0, 400, 20):
        draw.line([0, y, 400, y], fill=(40, 90, 170), width=1)
    draw.rectangle([40, 40, 360, 360], outline=(255, 255, 255), width=3)
    draw.line([40, 200, 360, 200], fill=(255, 255, 255), width=2)
    draw.line([200, 40, 200, 360], fill=(255, 255, 255), width=2)
    draw.text((60, 100), "LIVING 5.2m x 4.0m", fill=(255, 255, 255))
    draw.text((220, 100), "BEDROOM 4.0m x 3.8m", fill=(255, 255, 255))
    draw.text((60, 260), "KITCHEN 3.5m x 3.0m", fill=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _make_perceptual_duplicate_bytes(png_bytes: bytes) -> bytes:
    """
    Re-encode PNG bytes with maximum compression so byte-level MD5 differs
    while perceptual 64-bit dHash remains identical.
    """
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=9)
    reencoded = buf.getvalue()
    assert reencoded != png_bytes
    return reencoded


@pytest.fixture(scope="module")
def vision_extractor() -> VisionExtractor:
    return VisionExtractor(enable_clip_audit=True)


@pytest.fixture(scope="module")
def hybrid_predictor(vision_extractor: VisionExtractor) -> HybridPredictor:
    return HybridPredictor(vision_extractor=vision_extractor)


def test_tabular_cleaner_and_single_listing():
    raw_df = pd.DataFrame(
        [
            {
                "property_id": 1,
                "price": 300,  # outlier (< 50k), should be dropped
                "built_up_area": 120.0,
                "category": "apartment",
                "bedrooms": 3.0,
                "city": "الرياض",
                "district": "النرجس",
                "lat": 24.83,
                "lng": 46.63,
                "property_age": 0,
            },
            {
                "property_id": 2,
                "price": 750000,
                "built_up_area": 150.0,
                "category": "apartment",
                "bedrooms": 3.0,
                "city": "الرياض",
                "district": "النرجس",
                "lat": 24.83,
                "lng": 46.63,
                "property_age": 1,
            },
            {
                "property_id": 3,
                "price": 620000,
                "built_up_area": 950.0,  # corrupted apartment area (> 500), should be rectified to 150.0
                "category": "apartment",
                "bedrooms": np.nan,  # should be imputed to 3.0
                "city": "جدة",
                "district": "السلامة",
                "lat": 21.59,
                "lng": 39.15,
                "property_age": 0,
            },
        ]
    )
    cleaned = clean_listings_dataframe(raw_df)
    assert len(cleaned) == 2
    assert (cleaned["price"] >= 50000).all()
    assert cleaned.loc[cleaned["property_id"] == 3, "bedrooms"].iloc[0] == 3.0
    assert cleaned.loc[cleaned["property_id"] == 3, "built_up_area"].iloc[0] == 150.0

    single_df = prepare_single_listing(
        {
            "city": "مدينة غير موجودة",
            "district": "حي تجريبي",
            "category": "شقة",
            "built_up_area": 165.0,
            "bedrooms": None,
            "property_age": 2,
            "lat": 24.8306,
            "lng": 46.6380,
            "price": 990000,
        }
    )
    assert single_df.shape[0] == 1
    assert single_df.iloc[0]["category"] == "apartment"
    assert single_df.iloc[0]["bedrooms"] == 4.0
    assert pytest.approx(single_df.iloc[0]["price_per_sqm"], rel=1e-4) == 6000.0


def test_vision_extractor_deduplication_and_clip_rejection(vision_extractor: VisionExtractor):
    synthetic_png = _make_synthetic_floorplan_flyer_bytes()
    exact_duplicate_png = bytes(synthetic_png)  # triggers Stage A exact MD5 dedup
    reencoded_dup = _make_perceptual_duplicate_bytes(synthetic_png)  # triggers Stage A perceptual dHash dedup

    emb, audit = vision_extractor.extract([synthetic_png, exact_duplicate_png, reencoded_dup])

    assert emb.shape == (1280,)
    assert emb.dtype == np.float32
    assert audit["total_submitted"] == 3
    # Both exact MD5 and perceptual dHash duplicates must be removed
    assert audit["duplicates_removed"] == 2

    # When CLIP is active (online or cached), synthetic 2D blueprint/barcode graphic must be rejected (prob <= 0.52)
    assert audit["clip_audit_status"] == "active", (
        f"Expected active CLIP audit, got status='{audit['clip_audit_status']}'"
    )
    assert audit["clip_rejected"] == 1
    assert audit["valid_images_used"] == 0
    assert np.allclose(emb, np.zeros(1280, dtype=np.float32))


def test_vision_extractor_efficientnet_embedding_output():
    """Verify Stage C EfficientNetB0 produces non-zero (1280,) float32 embeddings on accepted images."""
    extractor_no_clip = VisionExtractor(enable_clip_audit=False)
    sample_bytes = _make_synthetic_floorplan_flyer_bytes()

    emb, audit = extractor_no_clip.extract([sample_bytes, sample_bytes])
    assert emb.shape == (1280,)
    assert emb.dtype == np.float32
    assert audit["duplicates_removed"] == 1
    assert audit["valid_images_used"] == 1
    assert np.linalg.norm(emb) > 0.0
    assert not np.isnan(emb).any()


def test_hybrid_predictor_5fold_riyadh_listing(hybrid_predictor: HybridPredictor):
    assert len(hybrid_predictor.folds) == 5

    riyadh_payload = {
        "city": "الرياض",
        "district": "النرجس",
        "category": "apartment",
        "built_up_area": 165.0,
        "bedrooms": 4.0,
        "property_age": 0,
        "lat": 24.8306,
        "lng": 46.6380,
    }

    # 1. Inference WITHOUT images
    res_no_img = hybrid_predictor.predict(payload=riyadh_payload, images=None)
    assert 200_000 <= res_no_img["predicted_price_sar"] <= 3_500_000
    assert res_no_img["confidence_low_sar"] < res_no_img["predicted_price_sar"] < res_no_img["confidence_high_sar"]
    assert res_no_img["lgbm_price_sar"] > 0
    assert res_no_img["nn_price_sar"] > 0
    assert res_no_img["price_per_sqm"] > 1000
    assert res_no_img["image_audit_summary"]["valid_images_used"] == 0

    # 2. Inference WITH uploaded images (synthetic duplicate pair goes through full 3-stage pipeline)
    synthetic_png = _make_synthetic_floorplan_flyer_bytes()
    res_with_img = hybrid_predictor.predict(
        payload=riyadh_payload,
        images=[synthetic_png, synthetic_png],
    )
    assert 200_000 <= res_with_img["predicted_price_sar"] <= 3_500_000
    assert res_with_img["image_audit_summary"]["total_submitted"] == 2
    assert res_with_img["image_audit_summary"]["duplicates_removed"] == 1
    assert res_with_img["image_audit_summary"]["clip_rejected"] == 1

    # 3. Inference WITH a non-zero 1280-dim EfficientNet embedding (verifying vision stream changes NN output)
    rng = np.random.default_rng(42)
    sample_vis = rng.normal(loc=0.2, scale=0.3, size=(1280,)).astype(np.float32)
    res_with_emb = hybrid_predictor.predict(
        payload=riyadh_payload,
        vision_embedding=sample_vis,
    )
    assert 200_000 <= res_with_emb["predicted_price_sar"] <= 3_500_000
    assert res_with_emb["lgbm_price_sar"] == res_no_img["lgbm_price_sar"]
    assert res_with_emb["nn_price_sar"] != res_no_img["nn_price_sar"]


def test_advisor_bilingual_fallback():
    advisor = GeminiAdvisor()
    advisor.api_key = ""  # force deterministic rule-based fallback without external API call
    res = advisor.generate_report(
        features={
            "city": "الرياض",
            "district": "النرجس",
            "category": "apartment",
            "built_up_area": 165.0,
            "bedrooms": 4.0,
            "property_age": 0,
            "lat": 24.8306,
            "lng": 46.6380,
        },
        prediction={
            "predicted_price_sar": 950000.0,
            "lgbm_price_sar": 940000.0,
            "nn_price_sar": 960000.0,
            "confidence_low_sar": 862505.0,
            "confidence_high_sar": 1037495.0,
            "price_per_sqm": 5757.58,
            "image_audit_summary": {
                "total_submitted": 4,
                "duplicates_removed": 1,
                "clip_rejected": 1,
                "valid_images_used": 2,
            },
        },
    )
    assert res["provider"] == "rule_based_fallback"
    assert "English Valuation Report" in res["report_markdown"]
    assert "التقرير العقاري التقديري" in res["report_markdown"]
    assert '<div dir="rtl" style="text-align: right; line-height: 1.8;">' in res["report_markdown"]
    # Arabic section must use localized 'شقة' and never raw English 'apartment'
    ar_section = res["report_markdown"].split('<div dir="rtl"')[1]
    assert "شقة" in ar_section
    assert "apartment" not in ar_section.lower()


def test_batch_guardrails_and_execution(hybrid_predictor: HybridPredictor):
    base_df = generate_sample_template_df()

    # 1. Reject > 500 tabular rows
    oversized_tab = pd.concat([base_df] * 130, ignore_index=True)  # 520 rows
    assert len(oversized_tab) > MAX_TABULAR_ROWS
    with pytest.raises(BatchValidationError, match="500"):
        validate_batch_inputs(oversized_tab)

    # 2. Reject > 30 image-backed rows
    oversized_mm = pd.concat([base_df.iloc[[0]]] * (MAX_MULTIMODAL_ROWS + 1), ignore_index=True)
    oversized_mm["image_urls"] = "https://example.com/photo.jpg"
    with pytest.raises(BatchValidationError, match="30"):
        validate_batch_inputs(oversized_mm)

    # 3. Reject > 25 MB ZIP archive
    with pytest.raises(BatchValidationError, match="25 MB"):
        validate_batch_inputs(base_df, zip_size_bytes=MAX_ZIP_BYTES + 1)

    # 4. Run clean 4-row tabular-only batch without writing to cloud DB
    result_df, summary = process_batch_dataframe(
        df=base_df,
        predictor=hybrid_predictor,
        zip_source=None,
        origin="pytest_smoke",
        log_to_db=False,
    )
    for col in (
        "predicted_price_sar",
        "confidence_low_sar",
        "confidence_high_sar",
        "price_per_sqm",
        "valid_images_used",
        "valuation_mode",
    ):
        assert col in result_df.columns
    assert summary["row_count"] == 4
    assert summary["tabular_only_rows"] == 4
    assert summary["multimodal_rows"] == 0
    assert (result_df["valuation_mode"] == "Tabular-Only").all()
    assert (result_df["predicted_price_sar"] >= 150_000).all()
