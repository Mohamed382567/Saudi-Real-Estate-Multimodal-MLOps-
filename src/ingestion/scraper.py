"""
Gentle, Throttled Automated Wasalt Real Estate Ingestion Pipeline.

Features:
  - Multi-key RapidAPI rotation (`RAPIDAPI_KEY_1`..`RAPIDAPI_KEY_5`, fallback `RAPIDAPI_KEYS`)
    with automatic failover on HTTP 429 / quota exhaustion
  - Throttled CLI flags (`--max-pages 2`, `--max-listings 60`, `--delay 1.5`, `--dry-run`)
  - Exact 4-stage `resolve_bedroom_count()` parser + `Others` image category exclusion
  - Tabular parity via `clean_tabular_dataframe()` (supported Saudi cities + apartment/floor only)
  - Batched 3-stage `VisionExtractor` with decoupled `ingestion_clip_threshold` (0.54)
    (MD5/dHash dedup -> CLIP >= 0.54 -> EfficientNetB0 1280-dim, max 8 valid photos)
  - Drops any listing with 0 CLIP-valid real photos
  - Upserts strictly into isolated `saudi_real_estate_db.listings` (`assert db.name == "saudi_real_estate_db"`)
    with `trained: False` and 1280-float `vision_embedding` (no raw image binaries stored)

Usage:
    python -m src.ingestion.scraper --max-pages 2 --max-listings 60 --delay 1.5
    python -m src.ingestion.scraper --max-pages 1 --max-listings 5 --dry-run
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config_loader import REQUIRED_DB_NAME, get_isolated_mongodb, load_config, load_env
from src.features.cleaner import clean_tabular_dataframe, normalize_category
from src.features.vision_extractor import VisionExtractor

logger = logging.getLogger(__name__)

SUPPORTED_SAUDI_CITIES: set[str] = {
    "الرياض",
    "جدة",
    "الدمام",
    "الخبر",
    "مكة المكرمة",
    "المدينة المنورة",
    "الطائف",
    "جازان",
}

SUPPORTED_CATEGORIES: set[str] = {"apartment", "floor"}

IMAGE_DOWNLOAD_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}


def load_rapidapi_keys_from_env() -> list[str]:
    """Load `RAPIDAPI_KEY_1`..`RAPIDAPI_KEY_5` from environment (fallback: comma-separated `RAPIDAPI_KEYS`)."""
    load_env()
    keys: list[str] = []
    for idx in range(1, 6):
        val = os.getenv(f"RAPIDAPI_KEY_{idx}", "").strip().replace(" ", "")
        if val and val not in keys:
            keys.append(val)

    if not keys:
        csv_keys = os.getenv("RAPIDAPI_KEYS", "")
        for raw in csv_keys.split(","):
            val = raw.strip().replace(" ", "")
            if val and val not in keys:
                keys.append(val)
    return keys


class APIKeyRotator:
    """Manages multi-key RapidAPI quota allocation, throttling, and automatic failover on HTTP 429/quota errors."""

    def __init__(
        self,
        keys: list[str],
        host: str,
        timeout: int = 12,
        delay: float = 1.5,
    ) -> None:
        cleaned = [k.strip().replace(" ", "") for k in keys if k and k.strip()]
        if not cleaned:
            raise ValueError("APIKeyRotator requires at least one non-empty RapidAPI key.")
        self.keys = cleaned
        self.host = host
        self.timeout = int(timeout)
        self.delay = max(0.0, float(delay))
        self.active_index = 0

    def get_headers(self) -> dict[str, str]:
        return {
            "X-RapidAPI-Key": self.keys[self.active_index],
            "X-RapidAPI-Host": self.host,
        }

    def rotate_to_next_key(self) -> bool:
        if self.active_index < len(self.keys) - 1:
            self.active_index += 1
            logger.warning(
                "Rate limit / quota reached. Rotating to RapidAPI key %d/%d.",
                self.active_index + 1,
                len(self.keys),
            )
            return True
        logger.error("All %d RapidAPI keys have exhausted their quota.", len(self.keys))
        return False

    @staticmethod
    def _is_quota_error(response: requests.Response) -> bool:
        if response.status_code == 429:
            return True
        if response.status_code == 403:
            body = (response.text or "").lower()
            if any(tok in body for tok in ("quota", "exceeded", "limit", "rate", "subscribed")):
                return True
        return False

    def send_request(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        max_retries: int = 3,
    ) -> requests.Response | None:
        retries_left = max_retries
        while True:
            try:
                if self.delay > 0:
                    time.sleep(self.delay)
                response = requests.get(
                    url,
                    headers=self.get_headers(),
                    params=params,
                    timeout=self.timeout,
                )
                if self._is_quota_error(response):
                    if self.rotate_to_next_key():
                        continue
                    return None
                return response
            except requests.RequestException as exc:
                logger.warning("Network exception during RapidAPI call: %s", exc)
                retries_left -= 1
                if retries_left <= 0:
                    return None
                time.sleep(min(1.5, max(0.2, self.delay)))


def resolve_bedroom_count(property_card: dict[str, Any]) -> int | None:
    """
    4-stage bedroom extraction fallback matching `reference_artifacts/scraper_reference.py`:
      1. Direct API field (`bedrooms`)
      2. Nested attributes dictionary (`attributes.noOfBedrooms.value`)
      3. Arabic title regex (`(\\d+)\\s*غرف`)
      4. Image classification count (`classificationName == "bedroom"`)
    """
    # Stage 1: Direct key lookup
    direct_value = property_card.get("bedrooms")
    try:
        if direct_value is not None and int(float(direct_value)) > 0:
            return int(float(direct_value))
    except (TypeError, ValueError):
        pass

    # Stage 2: Nested attributes dictionary
    attrs = property_card.get("attributes") or {}
    if isinstance(attrs, dict):
        no_beds = attrs.get("noOfBedrooms") or {}
        if isinstance(no_beds, dict):
            attr_value = no_beds.get("value")
            try:
                if attr_value is not None and int(float(attr_value)) > 0:
                    return int(float(attr_value))
            except (TypeError, ValueError):
                pass

    # Stage 3: Regex pattern matching against Arabic title
    listing_title = str(property_card.get("title") or "")
    regex_match = re.search(r"(\d+)\s*غرف", listing_title)
    if regex_match:
        val = int(regex_match.group(1))
        if val > 0:
            return val

    # Stage 4: Image classification count heuristic
    classifications = property_card.get("imageClassification") or []
    if isinstance(classifications, list):
        bedroom_tags = [
            item
            for item in classifications
            if isinstance(item, dict)
            and str(item.get("classificationName", "")).strip().lower() == "bedroom"
        ]
        if bedroom_tags:
            return len(bedroom_tags)

    return None


def filter_classified_images(
    images: list[str],
    classifications: list[dict[str, Any]] | None,
    max_limit: int = 20,
) -> list[str]:
    """Exclude noise/logos/QR codes classified as `Others` while retaining architectural photos."""
    classification_map: dict[str, str] = {}
    for item in classifications or []:
        if isinstance(item, dict) and item.get("name"):
            classification_map[str(item["name"])] = str(item.get("classificationName", "valid"))

    curated_urls: list[str] = []
    for url in images or []:
        if not isinstance(url, str) or not url.strip():
            continue
        file_identifier = url.split("?")[0].split("/")[-1]
        category = classification_map.get(file_identifier, "valid")
        if category.strip().lower() == "others":
            continue
        curated_urls.append(url)
        if len(curated_urls) >= max_limit:
            break
    return curated_urls


def download_image_bytes(
    source_url: str,
    timeout: int = 8,
    min_bytes: int = 5000,
) -> bytes | None:
    """Download an image into memory and verify HTTP 200 + minimum byte size."""
    try:
        response = requests.get(
            source_url,
            headers=IMAGE_DOWNLOAD_HEADERS,
            timeout=timeout,
        )
        if response.status_code == 200 and len(response.content) > min_bytes:
            return response.content
    except requests.RequestException:
        return None
    return None


def _fetch_existing_property_ids(cfg: dict[str, Any]) -> set[int]:
    client = None
    try:
        client, db = get_isolated_mongodb(cfg, timeout_ms=10000)
        assert db.name == "saudi_real_estate_db"
        listings_col = db[cfg["mongodb"]["listings_collection"]]
        return {
            int(doc["property_id"])
            for doc in listings_col.find({}, {"_id": 0, "property_id": 1})
            if doc.get("property_id") is not None
        }
    finally:
        if client is not None:
            client.close()


def _upsert_ingested_documents(
    cfg: dict[str, Any],
    documents: list[dict[str, Any]],
) -> dict[str, int]:
    from pymongo import UpdateOne

    if not documents:
        return {"upserted": 0, "matched": 0, "modified": 0}

    client = None
    try:
        client, db = get_isolated_mongodb(cfg, timeout_ms=15000)
        # CRITICAL DATABASE ISOLATION ASSERTION
        assert db.name == "saudi_real_estate_db", (
            f"CRITICAL ISOLATION VIOLATION: Refusing to write to database '{db.name}'."
        )
        listings_col = db[cfg["mongodb"]["listings_collection"]]
        listings_col.create_index("property_id", unique=True)

        upserted_total = 0
        matched_total = 0
        modified_total = 0
        batch_size = 50

        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            ops = [
                UpdateOne(
                    {"property_id": doc["property_id"]},
                    {"$setOnInsert": doc},
                    upsert=True,
                )
                for doc in batch
            ]
            assert db.name == "saudi_real_estate_db"
            res = listings_col.bulk_write(ops, ordered=False)
            upserted_total += res.upserted_count
            matched_total += res.matched_count
            modified_total += res.modified_count

        return {
            "upserted": upserted_total,
            "matched": matched_total,
            "modified": modified_total,
        }
    finally:
        if client is not None:
            client.close()


def run_ingestion(
    max_pages: int = 2,
    max_listings: int = 60,
    delay: float = 1.5,
    dry_run: bool = False,
    cfg: dict[str, Any] | None = None,
    rotator: APIKeyRotator | None = None,
    vision_extractor: VisionExtractor | None = None,
    existing_ids: set[int] | None = None,
) -> dict[str, Any]:
    """
    Execute a gentle, throttled Wasalt ingestion cycle:
      1. Discover up to `max_pages` / `max_listings` new listings in supported Saudi cities & categories.
      2. Clean tabular fields via `clean_tabular_dataframe()`.
      3. Run batched 3-stage `VisionExtractor` with `ingestion_clip_threshold` (0.54).
      4. Drop listings with 0 valid real photos after CLIP auditing.
      5. Upsert valid multimodal listings into `saudi_real_estate_db.listings` (`trained: False`).
    """
    config = cfg or load_config()
    ing_cfg = config["ingestion"]
    vision_cfg = config["vision"]

    host = os.getenv("RAPIDAPI_HOST", ing_cfg["rapidapi_host"]).strip()
    search_url = f"https://{host}{ing_cfg.get('search_endpoint', '/search-properties')}"
    card_url = f"https://{host}{ing_cfg.get('property_card_endpoint', '/property-map-card')}"
    property_for = ing_cfg.get("property_for", "sale")
    allowed_subtypes = set(ing_cfg.get("allowed_subtypes", ["شقة", "دور"]))
    max_gallery = int(ing_cfg.get("scraper_max_gallery_images", 20))
    min_img_bytes = int(ing_cfg.get("min_image_bytes", 5000))
    img_timeout = int(ing_cfg.get("image_timeout_sec", 8))
    req_timeout = int(ing_cfg.get("request_timeout_sec", 12))
    ingestion_clip_threshold = float(vision_cfg.get("ingestion_clip_threshold", 0.54))

    if rotator is None:
        keys = load_rapidapi_keys_from_env()
        rotator = APIKeyRotator(keys=keys, host=host, timeout=req_timeout, delay=delay)

    extractor = vision_extractor or VisionExtractor(cfg=config)

    if existing_ids is not None:
        seen_ids = set(existing_ids)
    elif dry_run:
        seen_ids = set()
    else:
        seen_ids = _fetch_existing_property_ids(config)

    raw_records: list[dict[str, Any]] = []
    image_urls_by_id: dict[int, list[str]] = {}
    pages_scanned = 0

    for page in range(1, max(1, int(max_pages)) + 1):
        if len(raw_records) >= max_listings:
            break

        pages_scanned += 1
        search_resp = rotator.send_request(
            search_url,
            params={"property_for": property_for, "page": page},
        )
        if search_resp is None or search_resp.status_code != 200:
            logger.warning("Stopping discovery at page %d (no HTTP 200 response).", page)
            break

        payload = search_resp.json().get("data", {})
        listings = payload.get("listings", [])
        if not listings:
            break

        for item in listings:
            if len(raw_records) >= max_listings:
                break

            prop_id = item.get("id")
            subtype = item.get("propertySubType")
            if not prop_id:
                continue
            try:
                prop_id_int = int(prop_id)
            except (TypeError, ValueError):
                continue

            if prop_id_int in seen_ids:
                continue
            if subtype and subtype not in allowed_subtypes:
                continue

            card_resp = rotator.send_request(card_url, params={"property_id": prop_id_int})
            if card_resp is None or card_resp.status_code != 200:
                continue

            card_data = card_resp.json().get("data", {}) or {}
            city = str(card_data.get("city") or "").strip()
            category = normalize_category(card_data.get("category") or subtype)

            if city not in SUPPORTED_SAUDI_CITIES:
                continue
            if category not in SUPPORTED_CATEGORIES:
                continue

            raw_gallery = card_data.get("images") or []
            classifications = card_data.get("imageClassification") or []
            curated_urls = filter_classified_images(
                raw_gallery, classifications, max_limit=max_gallery
            )
            if not curated_urls:
                continue

            price = card_data.get("price") or card_data.get("salePrice")
            built_area = card_data.get("builtUpAreaSqm")
            geo = card_data.get("coordinates") or {}
            lat = geo.get("lat")
            lng = geo.get("lng")
            if not price or not built_area or lat is None or lng is None:
                continue

            raw_records.append(
                {
                    "property_id": prop_id_int,
                    "price": price,
                    "built_up_area": built_area,
                    "category": category,
                    "bedrooms": resolve_bedroom_count(card_data),
                    "city": city,
                    "district": str(card_data.get("district") or "Unspecified").strip() or "Unspecified",
                    "lat": lat,
                    "lng": lng,
                    "property_age": card_data.get("propertyAgeYears", 0),
                    "is_rega_licensed": bool(card_data.get("isRegaLicensed", False)),
                }
            )
            image_urls_by_id[prop_id_int] = curated_urls
            seen_ids.add(prop_id_int)

    if not raw_records:
        summary = {
            "pages_scanned": pages_scanned,
            "raw_candidates": 0,
            "cleaned_candidates": 0,
            "dropped_zero_valid_photos": 0,
            "valid_multimodal_listings": 0,
            "upserted": 0,
            "dry_run": dry_run,
            "ingestion_clip_threshold": ingestion_clip_threshold,
        }
        logger.info("Ingestion complete: %s", summary)
        return summary

    # Apply exact tabular cleaning parity with training notebook
    cleaned_df = clean_tabular_dataframe(pd.DataFrame(raw_records), cfg=config)

    ingested_at = datetime.now(timezone.utc).isoformat()
    valid_documents: list[dict[str, Any]] = []
    dropped_zero_photos = 0

    for _, row in cleaned_df.iterrows():
        prop_id_int = int(row["property_id"])
        urls = image_urls_by_id.get(prop_id_int, [])

        img_bytes_list: list[bytes] = []
        for url in urls[:12]:
            content = download_image_bytes(url, timeout=img_timeout, min_bytes=min_img_bytes)
            if content:
                img_bytes_list.append(content)

        if not img_bytes_list:
            dropped_zero_photos += 1
            continue

        embedding, audit = extractor.extract_from_sources(
            img_bytes_list,
            clip_threshold=ingestion_clip_threshold,
        )
        del img_bytes_list
        gc.collect()

        valid_used = int(audit.get("valid_images_used", 0))
        if valid_used <= 0:
            dropped_zero_photos += 1
            continue

        valid_documents.append(
            {
                "property_id": prop_id_int,
                "price": int(round(float(row["price"]))),
                "log_price": float(row["log_price"]),
                "built_up_area": float(row["built_up_area"]),
                "price_per_sqm": float(row["price_per_sqm"]),
                "category": str(row["category"]),
                "bedrooms": float(row["bedrooms"]),
                "city": str(row["city"]),
                "district": str(row["district"]),
                "lat": float(row["lat"]),
                "lng": float(row["lng"]),
                "property_age": int(row["property_age"]),
                "is_rega_licensed": bool(row.get("is_rega_licensed", False)),
                "image_urls": urls[:8],
                "image_count": valid_used,
                "vision_embedding": [float(x) for x in embedding.astype(np.float32).tolist()],
                "source": "rapidapi_weekly_ingestion",
                "trained": False,
                "ingested_at": ingested_at,
                "clip_threshold_used": ingestion_clip_threshold,
            }
        )

    upsert_stats = {"upserted": 0, "matched": 0, "modified": 0}
    if not dry_run and valid_documents:
        upsert_stats = _upsert_ingested_documents(config, valid_documents)

    summary = {
        "pages_scanned": pages_scanned,
        "raw_candidates": len(raw_records),
        "cleaned_candidates": int(len(cleaned_df)),
        "dropped_zero_valid_photos": dropped_zero_photos,
        "valid_multimodal_listings": len(valid_documents),
        "upserted": upsert_stats["upserted"],
        "dry_run": dry_run,
        "database": REQUIRED_DB_NAME,
        "ingestion_clip_threshold": ingestion_clip_threshold,
    }
    print(f"[INGESTION SUMMARY] {summary}")
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description="Gentle, throttled Wasalt multimodal real estate ingestion pipeline."
    )
    parser.add_argument("--max-pages", type=int, default=2, help="Max discovery pages per run (default: 2)")
    parser.add_argument("--max-listings", type=int, default=60, help="Max candidate listings per run (default: 60)")
    parser.add_argument("--delay", type=float, default=1.5, help="Throttle delay in seconds between API calls (default: 1.5)")
    parser.add_argument("--dry-run", action="store_true", help="Run without writing to MongoDB")
    args = parser.parse_args()

    run_ingestion(
        max_pages=args.max_pages,
        max_listings=args.max_listings,
        delay=args.delay,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] Ingestion failed: {exc}", file=sys.stderr)
        sys.exit(1)
