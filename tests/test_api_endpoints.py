"""
Fast, isolated API & Copilot endpoint tests (mocked MongoDB/Gemini/external I/O for CI).

Covers:
  - GET  /health
  - POST /predict (without images & with uploaded images)
  - POST /predict-batch (valid CSV + compact summary-only DB logging + 500/30/25MB guardrails)
  - GET  /monitoring/summary
  - RealEstateCopilot chat & stream_chat (out-of-scope city refusal, sample-size honesty,
    multi-turn history window, Tab 1 shared valuation state)
  - Warm single-listing tabular inference latency assertion (< 500 ms)
"""

from __future__ import annotations

import io
import time
import zipfile
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api.main as api_main
from src.config_loader import REPO_ROOT
from src.inference.batch_processor import MAX_MULTIMODAL_ROWS, MAX_TABULAR_ROWS, generate_sample_template_df
from src.inference.predictor import HybridPredictor
from src.llm.copilot import RealEstateCopilot


class _FakeCollection:
    def __init__(self, docs: list[dict[str, Any]] | None = None) -> None:
        self.docs = list(docs or [])
        self.inserted: list[dict[str, Any]] = []

    def count_documents(self, query: dict[str, Any]) -> int:
        if not query:
            return len(self.docs)
        return sum(1 for d in self.docs if all(d.get(k) == v for k, v in query.items()))

    def find(self, query: dict[str, Any], _proj: dict[str, Any] | None = None):
        if not query:
            return list(self.docs)
        out = []
        for d in self.docs:
            match = True
            for k, v in query.items():
                if isinstance(v, dict) and "$ne" in v:
                    if d.get(k) == v["$ne"]:
                        match = False
                elif d.get(k) != v:
                    match = False
            if match:
                out.append(d)
        return out

    def insert_one(self, doc: dict[str, Any]):
        self.inserted.append(doc)
        self.docs.append(doc)
        return MagicMock(inserted_id="mock_id")


class _FakeDB:
    name = "saudi_real_estate_db"

    def __init__(self, listings_docs: list[dict[str, Any]], logs_docs: list[dict[str, Any]]) -> None:
        self.collections = {
            "listings": _FakeCollection(listings_docs),
            "prediction_logs": _FakeCollection(logs_docs),
        }

    def command(self, cmd: str):
        assert cmd == "ping"
        return {"ok": 1}

    def __getitem__(self, key: str) -> _FakeCollection:
        return self.collections[key]


class _FakePredictor:
    model_version = "1.0"
    embedding_dim = 1280
    folds = [1, 2, 3, 4, 5]

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    def predict(self, payload: dict[str, Any], images=None, vision_embedding=None) -> dict[str, Any]:
        area = float(payload.get("built_up_area") or 160.0)
        pred_sar = round(area * 5800.0, 2)
        n_imgs = len(images) if images else 0
        return {
            "predicted_price_sar": pred_sar,
            "lgbm_price_sar": round(pred_sar * 0.99, 2),
            "nn_price_sar": round(pred_sar * 1.01, 2),
            "confidence_low_sar": round(pred_sar * (1 - 0.0921), 2),
            "confidence_high_sar": round(pred_sar * (1 + 0.0921), 2),
            "confidence_margin_pct": 9.21,
            "price_per_sqm": round(pred_sar / area, 2),
            "model_version": self.model_version,
            "n_folds": 5,
            "sanitized_features": {
                "built_up_area": area,
                "bedrooms": float(payload.get("bedrooms") or 4.0),
                "property_age": int(payload.get("property_age") or 0),
                "lat": float(payload.get("lat") or 24.8306),
                "lng": float(payload.get("lng") or 46.6380),
                "category": str(payload.get("category") or "apartment"),
                "city": str(payload.get("city") or "الرياض"),
                "district": str(payload.get("district") or "النرجس"),
            },
            "image_audit_summary": {
                "total_submitted": n_imgs,
                "unreadable_or_corrupt": 0,
                "duplicates_removed": 0,
                "clip_rejected": 0,
                "valid_images_total": n_imgs,
                "valid_images_used": min(n_imgs, 8),
                "clip_audit_enabled": True,
                "clip_threshold_used": 0.48,
                "clip_audit_status": "active" if n_imgs else "no_images_submitted",
                "per_image_results": [],
            },
        }


class _FakeAdvisor:
    def generate_report(self, features: dict[str, Any], prediction: dict[str, Any]) -> dict[str, Any]:
        return {
            "report_markdown": "### English Valuation Report\nMock\n\n---\n\n<div dir=\"rtl\">تقرير تجريبي</div>",
            "provider": "mock_gemini",
            "fallback_reason": None,
        }


def _make_sample_png_bytes() -> bytes:
    img = Image.new("RGB", (128, 128), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def mocked_api_env():
    from src.config_loader import load_config

    cfg = load_config()
    listings_docs = [
        {"property_id": 1, "price": 900000, "built_up_area": 160.0, "bedrooms": 4.0, "price_per_sqm": 5625.0, "city": "الرياض", "category": "apartment", "source": "baseline_942", "trained": True},
        {"property_id": 2, "price": 650000, "built_up_area": 140.0, "bedrooms": 3.0, "price_per_sqm": 4642.8, "city": "جدة", "category": "apartment", "source": "baseline_942", "trained": True},
        {"property_id": 3, "price": 780000, "built_up_area": 155.0, "bedrooms": 4.0, "price_per_sqm": 5032.2, "city": "الرياض", "category": "apartment", "source": "rapidapi_weekly_ingestion", "trained": False},
    ]
    fake_db = _FakeDB(listings_docs=listings_docs, logs_docs=[])
    fake_client = MagicMock()

    fake_state = {
        "cfg": cfg,
        "vision_extractor": MagicMock(),
        "predictor": _FakePredictor(cfg),
        "advisor": _FakeAdvisor(),
    }

    with (
        patch.object(api_main, "_ensure_initialized", return_value=fake_state),
        patch.object(api_main, "get_isolated_mongodb", return_value=(fake_client, fake_db)),
        patch("src.inference.batch_processor.get_isolated_mongodb", return_value=(fake_client, fake_db)),
    ):
        client = TestClient(api_main.app)
        yield client, fake_db


def test_health_endpoint(mocked_api_env):
    client, _fake_db = mocked_api_env
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["database"] == "saudi_real_estate_db"
    assert body["total_listings"] == 3
    assert body["untrained_listings"] == 1
    assert body["retrain_threshold"] == 300
    assert body["n_folds_loaded"] == 5


def test_predict_endpoint_without_and_with_images(mocked_api_env):
    client, fake_db = mocked_api_env

    # 1. Without images
    form = {
        "city": "الرياض",
        "district": "النرجس",
        "category": "apartment",
        "built_up_area": "165.0",
        "bedrooms": "4",
        "property_age": "0",
        "lat": "24.8306",
        "lng": "46.6380",
    }
    resp1 = client.post("/predict", data=form)
    assert resp1.status_code == 200
    d1 = resp1.json()
    assert d1["predicted_price_sar"] > 0
    assert d1["image_audit_summary"]["valid_images_used"] == 0
    assert d1["logged_to_db"] is True

    # 2. With uploaded image file
    png_bytes = _make_sample_png_bytes()
    resp2 = client.post(
        "/predict",
        data=form,
        files=[("images", ("room1.png", png_bytes, "image/png"))],
    )
    assert resp2.status_code == 200
    d2 = resp2.json()
    assert d2["image_audit_summary"]["total_submitted"] == 1
    assert d2["image_audit_summary"]["valid_images_used"] == 1
    assert len(fake_db.collections["prediction_logs"].inserted) == 2


def test_predict_batch_valid_and_guardrails(mocked_api_env):
    client, fake_db = mocked_api_env
    df = generate_sample_template_df()

    # 1. Valid 4-row CSV batch
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    resp = client.post(
        "/predict-batch",
        files={"file": ("batch.csv", csv_bytes, "text/csv")},
        data={"output_format": "json"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["row_count"] == 4
    assert body["summary"]["tabular_only_rows"] == 4
    assert len(body["results"]) == 4

    # Verify CRITICAL STORAGE RULE: only 1 compact batch_valuation summary doc logged, zero raw rows
    logged = fake_db.collections["prediction_logs"].inserted
    assert len(logged) == 1
    assert logged[0]["event_type"] == "batch_valuation"
    assert "results" not in logged[0]
    assert "file" not in logged[0]

    # 2. Reject > 500 tabular rows (HTTP 400)
    big_df = df.iloc[[0]].loc[df.iloc[[0]].index.repeat(MAX_TABULAR_ROWS + 1)]
    big_csv = big_df.to_csv(index=False).encode("utf-8")
    resp_big = client.post(
        "/predict-batch",
        files={"file": ("too_many.csv", big_csv, "text/csv")},
    )
    assert resp_big.status_code == 400
    assert "500" in resp_big.json()["detail"]

    # 3. Reject > 30 image-backed rows (HTTP 400)
    mm_df = df.iloc[[0]].loc[df.iloc[[0]].index.repeat(MAX_MULTIMODAL_ROWS + 1)].copy()
    mm_df["image_urls"] = "https://example.com/a.jpg"
    resp_mm = client.post(
        "/predict-batch",
        files={"file": ("too_many_mm.csv", mm_df.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert resp_mm.status_code == 400
    assert "30" in resp_mm.json()["detail"]

    # 4. Valid CSV + ZIP multimodal batch (1 image-backed row)
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("apt1.png", _make_sample_png_bytes())
    mm_ok_df = df.iloc[:2].copy()
    mm_ok_df.loc[mm_ok_df.index[0], "image_files"] = "apt1.png"
    resp_zip = client.post(
        "/predict-batch",
        files={
            "file": ("mixed.csv", mm_ok_df.to_csv(index=False).encode("utf-8"), "text/csv"),
            "images_zip": ("photos.zip", zip_buf.getvalue(), "application/zip"),
        },
        data={"output_format": "json"},
    )
    assert resp_zip.status_code == 200
    assert resp_zip.json()["summary"]["multimodal_rows"] == 1
    assert resp_zip.json()["summary"]["tabular_only_rows"] == 1


def test_monitoring_summary_endpoint(mocked_api_env):
    client, _fake_db = mocked_api_env
    resp = client.get("/monitoring/summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["database"] == "saudi_real_estate_db"
    assert body["baseline_count"] == 2
    assert body["new_listings_count"] == 1
    assert body["retraining"]["untrained_listings"] == 1
    assert body["retraining"]["threshold"] == 300
    assert body["retraining"]["retrain_ready"] is False


def test_copilot_stream_and_guardrails_offline():
    """Verify RealEstateCopilot chat & stream_chat guardrails without consuming external API quota."""
    fake_market = {
        "source": "mock_db",
        "total_listings": 942,
        "primary_cities": ["الرياض", "جدة", "المدينة المنورة"],
        "city_stats": {
            "الرياض": {"listing_count": 381, "data_density_tier": "data_rich", "median_price_sar": 900000, "median_price_per_sqm": 6192},
            "جدة": {"listing_count": 306, "data_density_tier": "data_rich", "median_price_sar": 650000, "median_price_per_sqm": 5030},
            "المدينة المنورة": {"listing_count": 11, "data_density_tier": "low_sample", "median_price_sar": 700000, "median_price_per_sqm": 2843},
        },
        "category_stats": {"apartment": {"count": 756}, "floor": {"count": 186}},
        "overall": {"median_price_sar": 650000},
    }

    with patch("src.llm.copilot.get_cached_market_summary", return_value=fake_market):
        copilot = RealEstateCopilot()
        copilot.api_key = ""  # force deterministic offline path for CI speed & zero quota usage

        # 1. Out-of-scope city refusal
        refusal = copilot.chat("What is the apartment price in Tabuk?")
        assert "does not currently cover" in refusal["reply"].lower()

        # 2. Sample-size transparency on Madinah via stream_chat
        chunks = list(copilot.stream_chat("Compare Riyadh and Madinah prices"))
        assert chunks[-1]["done"] is True
        assert "11 listings" in chunks[-1]["reply"]
        assert "6,192" in chunks[-1]["reply"]

        # 3. Tab 1 linked valuation discussion + multi-turn history
        val_state = {
            "predicted_price_sar": 950000.0,
            "confidence_low_sar": 862505.0,
            "confidence_high_sar": 1037495.0,
            "price_per_sqm": 5757.58,
            "lgbm_price_sar": 940000.0,
            "nn_price_sar": 960000.0,
            "sanitized_features": {"city": "الرياض", "district": "النرجس", "category": "apartment", "built_up_area": 165.0},
            "image_audit_summary": {"total_submitted": 0, "valid_images_used": 0},
        }
        val_reply = copilot.chat(
            "How should I negotiate my property valuation?",
            history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
            latest_valuation=val_state,
        )
        assert "950,000" in val_reply["reply"]


@pytest.mark.skipif(
    not (REPO_ROOT / "reference_artifacts" / "hybrid_model_bundle" / "metadata.json").exists(),
    reason="Local hybrid_model_bundle not present in minimal CI checkout",
)
def test_single_listing_tabular_inference_latency_under_500ms():
    """Verify warm direct-eager 5-fold HybridPredictor latency is strictly under 500 ms."""
    predictor = HybridPredictor()
    payload = {
        "city": "الرياض",
        "district": "النرجس",
        "category": "apartment",
        "built_up_area": 165.0,
        "bedrooms": 4.0,
        "property_age": 0,
        "lat": 24.8306,
        "lng": 46.6380,
    }
    zero_vis = np.zeros(1280, dtype=np.float32)

    # Warm up TF eager tensors once
    _ = predictor.predict(payload=payload, vision_embedding=zero_vis)

    t0 = time.perf_counter()
    res = predictor.predict(payload=payload, vision_embedding=zero_vis)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert res["predicted_price_sar"] > 100_000
    assert elapsed_ms < 500.0, f"Warm 5-fold tabular inference took {elapsed_ms:.1f} ms (>= 500 ms)"
