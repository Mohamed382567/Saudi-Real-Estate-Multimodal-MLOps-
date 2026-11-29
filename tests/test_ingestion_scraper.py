"""
Isolated unit tests for the gentle Wasalt ingestion pipeline (`src/ingestion/scraper.py`)
and decoupled CLIP threshold behavior (`0.54` ingestion vs. `0.48` inference).
"""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from src.features.vision_extractor import VisionExtractor
from src.ingestion.scraper import (
    APIKeyRotator,
    filter_classified_images,
    resolve_bedroom_count,
    run_ingestion,
)


def _mock_response(status_code: int, json_data: dict | None = None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    resp.text = text
    return resp


def _make_png_bytes(color: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (128, 128), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_api_key_rotator_429_and_quota_failover():
    rotator = APIKeyRotator(keys=["key_1", "key_2", "key_3"], host="example.rapidapi.com", delay=0.0)
    responses = [
        _mock_response(429, text="Too Many Requests"),
        _mock_response(403, text="You have exceeded the MONTHLY quota"),
        _mock_response(200, json_data={"ok": True}),
    ]
    with patch("src.ingestion.scraper.requests.get", side_effect=responses) as mock_get:
        resp = rotator.send_request("https://example.rapidapi.com/search-properties")
        assert resp is not None and resp.status_code == 200
        assert rotator.active_index == 2
        assert mock_get.call_count == 3
        # Verify final call used key_3
        assert mock_get.call_args_list[-1].kwargs["headers"]["X-RapidAPI-Key"] == "key_3"

    # Exhausting all keys returns None cleanly
    rotator_exhaust = APIKeyRotator(keys=["only_key"], host="example.rapidapi.com", delay=0.0)
    with patch("src.ingestion.scraper.requests.get", return_value=_mock_response(429)):
        assert rotator_exhaust.send_request("https://example.rapidapi.com/search-properties") is None


def test_resolve_bedroom_count_all_4_stages():
    # Stage 1: direct field
    assert resolve_bedroom_count({"bedrooms": 5}) == 5
    # Stage 2: nested attributes
    assert resolve_bedroom_count({"bedrooms": None, "attributes": {"noOfBedrooms": {"value": "3"}}}) == 3
    # Stage 3: Arabic title regex
    assert resolve_bedroom_count({"title": "شقة فاخرة 4 غرف نوم بالرياض"}) == 4
    # Stage 4: imageClassification bedroom tags
    assert (
        resolve_bedroom_count(
            {
                "title": "شقة للبيع",
                "imageClassification": [
                    {"name": "1.jpg", "classificationName": "bedroom"},
                    {"name": "2.jpg", "classificationName": "living_room"},
                    {"name": "3.jpg", "classificationName": "bedroom"},
                ],
            }
        )
        == 2
    )
    # Fallback None when unresolved
    assert resolve_bedroom_count({"title": "شقة للبيع"}) is None


def test_filter_classified_images_excludes_others():
    urls = [
        "https://cdn.example.com/imgs/room1.jpg",
        "https://cdn.example.com/imgs/logo_qr.jpg",
        "https://cdn.example.com/imgs/kitchen.jpg?w=800",
        "https://cdn.example.com/imgs/banner.jpg",
    ]
    classifications = [
        {"name": "room1.jpg", "classificationName": "living_room"},
        {"name": "logo_qr.jpg", "classificationName": "Others"},
        {"name": "kitchen.jpg", "classificationName": "kitchen"},
        {"name": "banner.jpg", "classificationName": "others"},
    ]
    filtered = filter_classified_images(urls, classifications, max_limit=20)
    assert filtered == [
        "https://cdn.example.com/imgs/room1.jpg",
        "https://cdn.example.com/imgs/kitchen.jpg?w=800",
    ]


def test_decoupled_clip_thresholds_ingestion_054_vs_inference_048():
    """Borderline photo (prob_valid=0.51) must be REJECTED at 0.54 (ingestion) and ACCEPTED at 0.48 (inference)."""
    extractor = VisionExtractor(enable_clip_audit=True)
    assert extractor.ingestion_clip_threshold == 0.54
    assert extractor.inference_clip_threshold == 0.48

    borderline_prob = 0.51
    sample_img = _make_png_bytes((120, 140, 160))

    def _fake_clip_batch(images, clip_threshold=None):
        thresh = clip_threshold if clip_threshold is not None else extractor.inference_clip_threshold
        return [
            (
                borderline_prob >= thresh,
                borderline_prob,
                "accepted_real_photo" if borderline_prob >= thresh else "rejected_noise_or_synthetic",
            )
            for _ in images
        ]

    fake_cnn = MagicMock()
    fake_cnn.side_effect = lambda tensor, training=False: MagicMock(
        numpy=lambda: np.ones((tensor.shape[0], 1280), dtype=np.float32) * 0.25
    )

    with (
        patch.object(extractor, "score_images_batch_with_clip", side_effect=_fake_clip_batch),
        patch("src.features.vision_extractor._get_efficientnet_singleton", return_value=fake_cnn),
    ):
        # Ingestion threshold (0.54): 0.51 < 0.54 -> REJECTED
        emb_ing, aud_ing = extractor.extract_from_sources([sample_img], clip_threshold=0.54)
        assert aud_ing["clip_threshold_used"] == 0.54
        assert aud_ing["clip_rejected"] == 1
        assert aud_ing["valid_images_used"] == 0
        assert np.allclose(emb_ing, np.zeros(1280, dtype=np.float32))

        # Inference threshold (0.48): 0.51 >= 0.48 -> ACCEPTED
        emb_inf, aud_inf = extractor.extract_from_sources([sample_img], clip_threshold=0.48)
        assert aud_inf["clip_threshold_used"] == 0.48
        assert aud_inf["clip_rejected"] == 0
        assert aud_inf["valid_images_used"] == 1
        assert np.allclose(emb_inf, np.ones(1280, dtype=np.float32) * 0.25)


def test_ingestion_gentle_cap_and_drop_zero_clip_valid_photos():
    """Verify --max-listings cap, ingestion CLIP threshold 0.54, dropping 0-valid-photo listings, and upsert payload."""
    rotator = APIKeyRotator(keys=["test_key"], host="wasalt-saudi-data.p.rapidapi.com", delay=0.0)

    search_payload = {
        "data": {
            "listings": [
                {"id": 1001, "propertySubType": "شقة"},
                {"id": 1002, "propertySubType": "شقة"},
                {"id": 1003, "propertySubType": "شقة"},  # capped out by max_listings=2
            ]
        }
    }

    cards = {
        1001: {
            "data": {
                "price": 850000,
                "builtUpAreaSqm": 160.0,
                "category": "apartment",
                "bedrooms": 4,
                "city": "الرياض",
                "district": "النرجس",
                "coordinates": {"lat": 24.83, "lng": 46.63},
                "propertyAgeYears": 0,
                "images": ["https://img.test/valid_1001.jpg", "https://img.test/qr_1001.jpg"],
                "imageClassification": [
                    {"name": "valid_1001.jpg", "classificationName": "living_room"},
                    {"name": "qr_1001.jpg", "classificationName": "Others"},
                ],
            }
        },
        1002: {
            "data": {
                "price": 720000,
                "builtUpAreaSqm": 145.0,
                "category": "apartment",
                "bedrooms": 3,
                "city": "جدة",
                "district": "السلامة",
                "coordinates": {"lat": 21.59, "lng": 39.15},
                "propertyAgeYears": 1,
                "images": ["https://img.test/rejected_1002.jpg"],
                "imageClassification": [{"name": "rejected_1002.jpg", "classificationName": "living_room"}],
            }
        },
    }

    def _fake_send(url, params=None, max_retries=3):
        if "search-properties" in url:
            return _mock_response(200, search_payload)
        pid = params["property_id"]
        return _mock_response(200, cards[pid])

    def _fake_download(url, timeout=8, min_bytes=5000):
        # Tag bytes so fake VisionExtractor can accept 1001 and reject 1002
        return b"VALID_1001" if "1001" in url else b"REJECT_1002"

    fake_extractor = MagicMock()
    recorded_thresholds: list[float] = []

    def _fake_extract(img_bytes_list, clip_threshold=None):
        recorded_thresholds.append(clip_threshold)
        if img_bytes_list == [b"VALID_1001"]:
            return np.ones(1280, dtype=np.float32) * 0.5, {"valid_images_used": 1}
        return np.zeros(1280, dtype=np.float32), {"valid_images_used": 0}

    fake_extractor.extract_from_sources.side_effect = _fake_extract

    captured_docs: list[dict] = []

    def _fake_upsert(_cfg, docs):
        captured_docs.extend(docs)
        return {"upserted": len(docs), "matched": 0, "modified": 0}

    with (
        patch.object(rotator, "send_request", side_effect=_fake_send),
        patch("src.ingestion.scraper.download_image_bytes", side_effect=_fake_download),
        patch("src.ingestion.scraper._upsert_ingested_documents", side_effect=_fake_upsert),
    ):
        summary = run_ingestion(
            max_pages=2,
            max_listings=2,
            delay=0.0,
            dry_run=False,
            rotator=rotator,
            vision_extractor=fake_extractor,
            existing_ids=set(),
        )

    assert summary["raw_candidates"] == 2  # max_listings=2 cap enforced (1003 skipped)
    assert summary["dropped_zero_valid_photos"] == 1  # 1002 dropped
    assert summary["valid_multimodal_listings"] == 1  # only 1001 kept
    assert summary["upserted"] == 1
    assert recorded_thresholds == [0.54, 0.54]
    assert len(captured_docs) == 1
    assert captured_docs[0]["property_id"] == 1001
    assert captured_docs[0]["trained"] is False
    assert len(captured_docs[0]["vision_embedding"]) == 1280
