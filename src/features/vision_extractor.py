"""
3-Stage Multimodal Vision Auditing & Feature Extraction Pipeline (Batched & Accelerated).

100% parity with Section 5 & Cell 52 of `DLEstateProject.ipynb`:
- Stage A: Resize upon load (max 512px) + Dual-Layer Deduplication
             (exact byte-level MD5 on original bytes + 64-bit perceptual dHash)
- Stage B: Binary Zero-Shot CLIP Auditing (`openai/clip-vit-base-patch32`,
             via HF Inference API in production serving or local singleton in training)
- Stage C: Memory-safe Keras EfficientNetB0 forward pass (`cnn(single_tensor, training=False)`)
             capped at 8 valid images, mean-pooled into a (1280,) float32 vector (with zero-vector fallback).
"""

from __future__ import annotations

import base64
import gc
import hashlib
import io
import logging
import os
import threading
from pathlib import Path
from typing import Any, Sequence, Union

import numpy as np
import requests
from PIL import Image

from src.config_loader import load_config

logger = logging.getLogger(__name__)

ImageInput = Union[str, Path, bytes, bytearray, Image.Image]

MAX_LOAD_DIMENSION = 512

# Exact prompts from Section 5 (Cell 43) of DLEstateProject.ipynb
POSITIVE_PROMPTS: list[str] = [
    "a real camera photo of a furnished residential interior, living room, bedroom, or kitchen",
    "a real outdoor photograph taken from the street of an actual residential building exterior facade, villa, or balcony",
    "an authentic real-life camera snapshot of an actual home, apartment, or residential property",
]

NEGATIVE_PROMPTS: list[str] = [
    "an architectural 2D floor plan, blueprint, layout drawing, schematic map, or room dimension sketch",
    "a 3D architectural computer render, CGI mockup, virtual CAD illustration, or synthetic AI concept art",
    "a real estate promotional advertisement flyer, price table, poster, brochure, graphic banner, or barcode",
]

# Thread-safe lazy singletons
_CLIP_LOCK = threading.Lock()
_CLIP_BUNDLE: dict[str, Any] | None = None
_CLIP_LOAD_ERROR: str | None = None

_CNN_LOCK = threading.Lock()
_EFFICIENTNET_MODEL: Any = None


def extract_features(output: Any):
    """Safely extracts torch.Tensor whether CLIP output is a Tensor or ModelOutput object."""
    import torch

    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0, :]
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    return output[0]


def compute_md5_bytes(raw_bytes: bytes) -> str:
    """Compute exact byte-level MD5 digest."""
    return hashlib.md5(raw_bytes).hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """
    Compute 64-bit perceptual difference hash (dHash) matching Cell 47 of DLEstateProject.ipynb:
    grayscale -> resize((hash_size + 1, hash_size), LANCZOS) -> pixels[:, 1:] > pixels[:, :-1].
    """
    gray = image.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    pixels = np.array(gray)
    diff = pixels[:, 1:] > pixels[:, :-1]
    return hex(int("".join(["1" if b else "0" for b in diff.flatten()]), 2))[2:].zfill(16)


def _get_clip_singleton(model_name: str) -> tuple[dict[str, Any] | None, str | None]:
    """Lazily initialize CLIPModel, CLIPProcessor, and precomputed binary classifier weights."""
    global _CLIP_BUNDLE, _CLIP_LOAD_ERROR

    if _CLIP_BUNDLE is not None:
        return _CLIP_BUNDLE, None
    if _CLIP_LOAD_ERROR is not None:
        return None, _CLIP_LOAD_ERROR

    with _CLIP_LOCK:
        if _CLIP_BUNDLE is not None:
            return _CLIP_BUNDLE, None
        if _CLIP_LOAD_ERROR is not None:
            return None, _CLIP_LOAD_ERROR

        try:
            import torch
            from transformers import CLIPModel, CLIPProcessor

            torch.set_num_threads(1)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[VisionExtractor] Loading CLIP '{model_name}' on {device.upper()}...", flush=True)
            try:
                # Prefer local cache first to avoid unnecessary Hub HEAD retries offline
                clip_model = CLIPModel.from_pretrained(model_name, local_files_only=True).to(device)
                clip_processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
            except Exception:
                clip_model = CLIPModel.from_pretrained(model_name).to(device)
                clip_processor = CLIPProcessor.from_pretrained(model_name)
            clip_model.eval()

            with torch.no_grad():
                pos_inputs = clip_processor(
                    text=POSITIVE_PROMPTS, return_tensors="pt", padding=True
                ).to(device)
                pos_embeds = extract_features(clip_model.get_text_features(**pos_inputs))
                pos_embeds = pos_embeds / pos_embeds.norm(dim=-1, keepdim=True)
                unified_pos_vector = pos_embeds.mean(dim=0, keepdim=True)
                unified_pos_vector = unified_pos_vector / unified_pos_vector.norm(
                    dim=-1, keepdim=True
                )

                neg_inputs = clip_processor(
                    text=NEGATIVE_PROMPTS, return_tensors="pt", padding=True
                ).to(device)
                neg_embeds = extract_features(clip_model.get_text_features(**neg_inputs))
                neg_embeds = neg_embeds / neg_embeds.norm(dim=-1, keepdim=True)
                unified_neg_vector = neg_embeds.mean(dim=0, keepdim=True)
                unified_neg_vector = unified_neg_vector / unified_neg_vector.norm(
                    dim=-1, keepdim=True
                )

                binary_classifier_weights = torch.cat(
                    [unified_pos_vector, unified_neg_vector], dim=0
                )

            _CLIP_BUNDLE = {
                "model": clip_model,
                "processor": clip_processor,
                "weights": binary_classifier_weights,
                "device": device,
            }
            print(f"[VisionExtractor] CLIP '{model_name}' loaded successfully.", flush=True)
            return _CLIP_BUNDLE, None
        except Exception as exc:
            _CLIP_LOAD_ERROR = str(exc)
            print(f"[VisionExtractor] CLIP unavailable ({exc}); falling back gracefully.", flush=True)
            logger.warning(
                "CLIP audit model '%s' unavailable (%s); falling back gracefully without CLIP filtering.",
                model_name,
                exc,
            )
            return None, _CLIP_LOAD_ERROR


def _get_efficientnet_singleton():
    """Lazily initialize EfficientNetB0(weights='imagenet', include_top=False, pooling='avg')."""
    global _EFFICIENTNET_MODEL
    if _EFFICIENTNET_MODEL is not None:
        return _EFFICIENTNET_MODEL

    with _CNN_LOCK:
        if _EFFICIENTNET_MODEL is not None:
            return _EFFICIENTNET_MODEL
        from tensorflow.keras.applications import EfficientNetB0

        logger.info("Loading pretrained EfficientNetB0 (include_top=False, pooling='avg')...")
        _EFFICIENTNET_MODEL = EfficientNetB0(
            weights="imagenet",
            include_top=False,
            pooling="avg",
        )
        return _EFFICIENTNET_MODEL


def _downscale_image(img: Image.Image, max_dim: int = MAX_LOAD_DIMENSION) -> Image.Image:
    """Cap image longest edge at `max_dim` pixels upon load to accelerate downstream processing."""
    if max(img.size) > max_dim:
        resized = img.copy()
        resized.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
        return resized
    return img


def _load_image_and_bytes(
    item: ImageInput,
    idx: int,
    max_dim: int = MAX_LOAD_DIMENSION,
) -> tuple[Image.Image, bytes, str]:
    """
    Normalize path / raw bytes / PIL Image into `(RGB PIL Image <= 512px, original raw bytes, label)`.
    Preserves original bytes for exact MD5 deduplication while resizing the PIL image upon load.
    """
    if isinstance(item, (str, Path)):
        path = Path(item)
        raw_bytes = path.read_bytes()
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        return _downscale_image(img, max_dim=max_dim), raw_bytes, path.name

    if isinstance(item, (bytes, bytearray)):
        raw_bytes = bytes(item)
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        return _downscale_image(img, max_dim=max_dim), raw_bytes, f"upload_{idx + 1}"

    if isinstance(item, Image.Image):
        img = item.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return _downscale_image(img, max_dim=max_dim), buf.getvalue(), f"pil_image_{idx + 1}"

    raise TypeError(f"Unsupported image input type at index {idx}: {type(item).__name__}")


class VisionExtractor:
    """
    Production 3-Stage Image Auditor & EfficientNetB0 Embedding Extractor.

    Stage A: Load resize (max 512px) + Exact MD5 + 64-bit Perceptual dHash deduplication
    Stage B: Binary Zero-Shot CLIP real-photo auditing (HF API in serving / local singleton in training)
    Stage C: Memory-safe EfficientNetB0 forward pass (max 8 valid images, micro-batch 1) -> (1280,) float32
    """

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        enable_clip_audit: bool | None = None,
        max_load_dim: int = MAX_LOAD_DIMENSION,
    ) -> None:
        self.cfg = cfg or load_config()
        vision_cfg = self.cfg["vision"]
        audit_cfg = self.cfg["ingestion"]["image_audit"]

        self.embedding_dim: int = int(vision_cfg["embedding_dim"])
        self.max_images: int = int(vision_cfg["max_images_per_listing"])
        self.max_load_dim: int = int(max_load_dim)
        self.input_size: tuple[int, int] = (
            int(vision_cfg["input_size"][0]),
            int(vision_cfg["input_size"][1]),
        )
        self.clip_model_name: str = str(audit_cfg["clip_model"])
        self.ingestion_clip_threshold: float = float(
            vision_cfg.get(
                "ingestion_clip_threshold",
                audit_cfg.get("ingestion_clip_threshold", 0.54),
            )
        )
        self.inference_clip_threshold: float = float(
            vision_cfg.get(
                "inference_clip_threshold",
                audit_cfg.get("inference_clip_threshold", 0.48),
            )
        )
        self.clip_valid_threshold: float = self.inference_clip_threshold

        if enable_clip_audit is not None:
            self.enable_clip_audit = bool(enable_clip_audit)
        else:
            self.enable_clip_audit = bool(
                vision_cfg.get("enable_clip_audit", audit_cfg.get("enable_clip_audit", True))
            )

    def _score_batch_via_hf_api(
        self,
        images: Sequence[Image.Image],
        threshold: float,
    ) -> list[tuple[bool, float, str]] | None:
        """
        Score images via Hugging Face Serverless Inference API (Zero-Shot Image Classification)
        using the exact same `openai/clip-vit-base-patch32` model, prompts, and threshold without
        loading the 605 MB model into container RAM.
        """
        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        if not hf_token:
            return None

        api_url = f"https://router.huggingface.co/hf-inference/models/{self.clip_model_name}"
        headers = {
            "Authorization": f"Bearer {hf_token}",
            "Content-Type": "application/json",
        }
        candidate_labels = POSITIVE_PROMPTS + NEGATIVE_PROMPTS
        pos_set = set(POSITIVE_PROMPTS)

        results: list[tuple[bool, float, str]] = []
        try:
            for img in images:
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
                img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

                resp = requests.post(
                    api_url,
                    headers=headers,
                    json={
                        "inputs": img_b64,
                        "parameters": {"candidate_labels": candidate_labels},
                    },
                    timeout=15,
                )
                if resp.status_code != 200:
                    print(
                        f"[VisionExtractor] HF API returned {resp.status_code}; skipping heavy local CLIP.",
                        flush=True,
                    )
                    return None

                preds = resp.json()
                pos_score = sum(
                    float(item["score"])
                    for item in preds
                    if item.get("label") in pos_set
                )
                neg_score = sum(
                    float(item["score"])
                    for item in preds
                    if item.get("label") not in pos_set
                )
                total = pos_score + neg_score
                prob_valid = (pos_score / total) if total > 0 else 1.0
                is_valid = prob_valid >= threshold
                status = (
                    "accepted_real_photo"
                    if is_valid
                    else "rejected_noise_or_synthetic"
                )
                results.append((is_valid, prob_valid, status))

            return results
        except Exception as exc:
            print(f"[VisionExtractor] HF API error ({exc}); skipping heavy local CLIP.", flush=True)
            return None

    def score_images_batch_with_clip(
        self,
        images: Sequence[Image.Image],
        clip_threshold: float | None = None,
    ) -> list[tuple[bool, float, str]]:
        """
        Vectorized single-batch binary CLIP forward pass across all unique images.
        1) Uses local CLIP directly when `LOCAL_CLIP_ENABLED=true` (ingestion / Colab).
        2) On production serving (Render), uses Hugging Face Inference API when `HF_TOKEN` is set.
        3) Otherwise safely skips local CLIP so low-RAM containers (512 MB) never stall.
        """
        if not images:
            return []
        if not self.enable_clip_audit:
            return [(True, 1.0, "clip_disabled") for _ in images]

        threshold = (
            float(clip_threshold)
            if clip_threshold is not None
            else self.inference_clip_threshold
        )

        allow_local_clip = os.getenv("LOCAL_CLIP_ENABLED", "false").strip().lower() in {
            "1",
            "true",
            "yes",
        }

        if not allow_local_clip:
            api_results = self._score_batch_via_hf_api(images, threshold=threshold)
            if api_results is not None:
                return api_results
            return [(True, 1.0, "clip_skipped_low_mem") for _ in images]

        bundle, _err = _get_clip_singleton(self.clip_model_name)
        if bundle is None:
            return [(True, 1.0, "clip_fallback_offline") for _ in images]

        import torch

        clip_model = bundle["model"]
        clip_processor = bundle["processor"]
        binary_weights = bundle["weights"]
        device = bundle["device"]

        img_inputs = clip_processor(images=list(images), return_tensors="pt").to(device)
        with torch.no_grad():
            img_out = clip_model.get_image_features(**img_inputs)
            img_embeds = extract_features(img_out)
            img_embeds = img_embeds / img_embeds.norm(dim=-1, keepdim=True)

            logit_scale = clip_model.logit_scale.exp()
            logits = logit_scale * (img_embeds @ binary_weights.T)
            probs = logits.softmax(dim=-1).cpu().numpy()

        results: list[tuple[bool, float, str]] = []
        for row_probs in probs:
            prob_valid = float(row_probs[0])
            is_valid = prob_valid >= threshold
            status = "accepted_real_photo" if is_valid else "rejected_noise_or_synthetic"
            results.append((is_valid, prob_valid, status))
        return results

    def score_image_with_clip(
        self,
        image: Image.Image,
        clip_threshold: float | None = None,
    ) -> tuple[bool, float, str]:
        """Score a single RGB PIL Image using the vectorized binary CLIP ensemble."""
        return self.score_images_batch_with_clip([image], clip_threshold=clip_threshold)[0]

    def extract_from_sources(
        self,
        images: Sequence[ImageInput] | None,
        clip_threshold: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Run the full accelerated 3-stage pipeline on paths, raw bytes, or PIL images.

        Args:
            images: Sequence of file paths, raw image bytes, or PIL Images.
            clip_threshold: Optional CLIP acceptance threshold override.
                            Defaults to `vision.inference_clip_threshold` (0.48) for live UX;
                            unattended ingestion passes `vision.ingestion_clip_threshold` (0.54).
        """
        return self.extract(images=images, clip_threshold=clip_threshold)

    def extract(
        self,
        images: Sequence[ImageInput] | None,
        clip_threshold: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Run the full accelerated 3-stage pipeline on a sequence of images.

        Returns:
            embedding: np.ndarray of shape `(1280,)` and dtype `float32`
            audit_report: dict containing deduplication, CLIP auditing, and pooling stats
        """
        effective_threshold = (
            float(clip_threshold)
            if clip_threshold is not None
            else self.inference_clip_threshold
        )
        if not images:
            return (
                np.zeros(self.embedding_dim, dtype=np.float32),
                {
                    "total_submitted": 0,
                    "unreadable_or_corrupt": 0,
                    "duplicates_removed": 0,
                    "clip_rejected": 0,
                    "valid_images_total": 0,
                    "valid_images_used": 0,
                    "clip_audit_enabled": self.enable_clip_audit,
                    "clip_threshold_used": effective_threshold,
                    "clip_audit_status": "no_images_submitted",
                    "per_image_results": [],
                },
            )

        total_submitted = len(images)
        unreadable = 0
        duplicates_removed = 0
        clip_rejected = 0
        per_image_results: list[dict[str, Any]] = []

        # Stage A: Resize on load (<= 512px) + Dual-Layer Deduplication (MD5 + 64-bit dHash)
        seen_md5: set[str] = set()
        seen_dhash: set[str] = set()
        unique_images: list[tuple[Image.Image, str]] = []

        for idx, item in enumerate(images):
            try:
                img, raw_bytes, label = _load_image_and_bytes(
                    item, idx, max_dim=self.max_load_dim
                )
            except Exception as exc:
                unreadable += 1
                per_image_results.append(
                    {"image": f"item_{idx + 1}", "status": f"unreadable: {exc}", "prob_valid": 0.0}
                )
                continue

            file_md5 = compute_md5_bytes(raw_bytes)
            if file_md5 in seen_md5:
                duplicates_removed += 1
                per_image_results.append(
                    {"image": label, "status": "duplicate_exact_md5", "prob_valid": None}
                )
                continue

            file_dhash = compute_dhash(img, hash_size=8)
            if file_dhash in seen_dhash:
                duplicates_removed += 1
                per_image_results.append(
                    {"image": label, "status": "duplicate_perceptual_dhash", "prob_valid": None}
                )
                continue

            seen_md5.add(file_md5)
            seen_dhash.add(file_dhash)
            unique_images.append((img, label))

        # Stage B: Binary Zero-Shot CLIP Auditing (HF API in serving / local singleton in training)
        valid_images: list[Image.Image] = []
        clip_status_summary = "disabled" if not self.enable_clip_audit else "active"

        if unique_images:
            batch_pil = [pair[0] for pair in unique_images]
            clip_scores = self.score_images_batch_with_clip(
                batch_pil, clip_threshold=effective_threshold
            )
            for (img, label), (is_valid, prob_valid, status) in zip(unique_images, clip_scores):
                if status in {"clip_fallback_offline", "clip_skipped_low_mem"}:
                    clip_status_summary = status
                per_image_results.append(
                    {
                        "image": label,
                        "status": status,
                        "prob_valid": round(prob_valid, 4),
                    }
                )
                if is_valid:
                    valid_images.append(img)
                else:
                    clip_rejected += 1

        # Stage C: Memory-safe EfficientNetB0 Forward Pass (cap at 8 valid images, micro-batch 1)
        selected_images = valid_images[: self.max_images]
        if not selected_images:
            embedding = np.zeros(self.embedding_dim, dtype=np.float32)
        else:
            import tensorflow as tf
            from tensorflow.keras.applications.efficientnet import preprocess_input

            cnn = _get_efficientnet_singleton()
            acc_embedding = np.zeros(self.embedding_dim, dtype=np.float64)

            for img in selected_images:
                arr = np.asarray(
                    img.resize(self.input_size, Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
                single_batch = preprocess_input(np.expand_dims(arr, axis=0))
                vec = cnn(tf.convert_to_tensor(single_batch, dtype=tf.float32), training=False).numpy()[0]
                acc_embedding += vec.astype(np.float64)
                del arr, single_batch, vec

            embedding = (acc_embedding / len(selected_images)).astype(np.float32)
            gc.collect()

        assert embedding.shape == (self.embedding_dim,), (
            f"Expected embedding shape ({self.embedding_dim},), got {embedding.shape}"
        )
        assert embedding.dtype == np.float32

        audit_report = {
            "total_submitted": total_submitted,
            "unreadable_or_corrupt": unreadable,
            "duplicates_removed": duplicates_removed,
            "clip_rejected": clip_rejected,
            "valid_images_total": len(valid_images),
            "valid_images_used": len(selected_images),
            "clip_audit_enabled": self.enable_clip_audit,
            "clip_threshold_used": effective_threshold,
            "clip_audit_status": clip_status_summary,
            "per_image_results": per_image_results,
        }
        return embedding, audit_report