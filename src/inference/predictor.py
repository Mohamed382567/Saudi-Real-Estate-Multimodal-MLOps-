"""
5-Fold Hybrid Multimodal Real Estate Valuation Predictor.

Loads all 5 folds of the production `hybrid_model_bundle`:
- `scaler_fold_{1..5}.joblib` (RobustScaler)
- `encoder_fold_{1..5}.joblib` (OneHotEncoder)
- `lgb_fold_{1..5}.joblib` (LightGBM Regressor)
- `mm_nn_fold_{1..5}.keras` (Dual-Stream Multimodal NN)
- `metadata.json`

Supports local loading from `reference_artifacts/hybrid_model_bundle` with automatic
fallback download from the DagsHub MLflow Model Registry if the local bundle is absent.
"""

from __future__ import annotations

import json
import logging
import os
import time
import zipfile
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np

from src.config_loader import REPO_ROOT, load_config, load_env
from src.features.cleaner import prepare_single_listing
from src.features.vision_extractor import ImageInput, VisionExtractor

logger = logging.getLogger(__name__)


class HybridPredictor:
    """5-Fold LightGBM + Dual-Stream Multimodal NN ensemble inference engine."""

    def __init__(
        self,
        bundle_dir: Path | str | None = None,
        cfg: dict[str, Any] | None = None,
        vision_extractor: VisionExtractor | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.numeric_cols: list[str] = list(self.cfg["features"]["numeric_columns"])
        self.cat_cols: list[str] = list(self.cfg["features"]["categorical_columns"])
        self.n_folds: int = int(self.cfg["modeling"]["n_folds"])
        self.lgbm_weight: float = float(self.cfg["modeling"]["blend_weights"]["lgbm"])
        self.nn_weight: float = float(self.cfg["modeling"]["blend_weights"]["multimodal_nn"])
        self.confidence_margin_pct: float = float(
            self.cfg["modeling"]["confidence_margin_pct"]
        )
        self.embedding_dim: int = int(self.cfg["vision"]["embedding_dim"])
        self.vision_extractor = vision_extractor

        self.bundle_dir = self._resolve_bundle_dir(bundle_dir)
        self.metadata: dict[str, Any] = {}
        self.model_version: str = str(self.cfg["mlflow"]["baseline_version_label"])
        self.folds: list[dict[str, Any]] = []

        self._load_bundle()

    def _resolve_bundle_dir(self, bundle_dir: Path | str | None) -> Path:
        candidate = (
            Path(bundle_dir)
            if bundle_dir
            else REPO_ROOT / self.cfg["paths"]["hybrid_model_bundle_dir"]
        )
        if candidate.exists() and (candidate / "metadata.json").exists():
            return candidate

        # Check previously downloaded cache before hitting remote MLflow
        artifact_path = self.cfg["mlflow"]["artifact_path"]
        cached_bundle = REPO_ROOT / ".model_cache" / artifact_path
        if cached_bundle.exists() and (cached_bundle / "metadata.json").exists():
            return cached_bundle

        # Fallback: download registered bundle from DagsHub MLflow Model Registry
        logger.info(
            "Local bundle not found at %s; downloading from DagsHub MLflow Model Registry...",
            candidate,
        )
        return self._download_bundle_from_mlflow()

    def _download_bundle_from_mlflow(self) -> Path:
        import mlflow
        from mlflow.tracking import MlflowClient

        load_env()
        owner = os.getenv("DAGSHUB_USER_OWNER") or os.getenv("DAGSHUB_USERNAME")
        repo_name = os.getenv("DAGSHUB_REPO_NAME") or self.cfg.get("Project", {}).get("name")
        token = os.getenv("DAGSHUB_USER_TOKEN") or os.getenv("DAGSHUB_TOKEN")
        if not all([owner, repo_name, token]):
            raise FileNotFoundError(
                "Hybrid model bundle not found locally and DagsHub credentials are missing."
            )

        tracking_uri = os.getenv(
            "MLFLOW_TRACKING_URI",
            f"https://dagshub.com/{owner}/{repo_name}.mlflow",
        )
        os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
        os.environ["MLFLOW_TRACKING_USERNAME"] = owner
        os.environ["MLFLOW_TRACKING_PASSWORD"] = token
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "60")
        mlflow.set_tracking_uri(tracking_uri)

        model_name = self.cfg["mlflow"]["registered_model_name"]
        artifact_path = self.cfg["mlflow"]["artifact_path"]
        cache_dir = REPO_ROOT / ".model_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        last_err: Exception | None = None
        for attempt in range(1, 5):
            try:
                client = MlflowClient(tracking_uri=tracking_uri)
                versions = client.search_model_versions(f"name='{model_name}'")
                if not versions:
                    raise FileNotFoundError(
                        f"No registered versions found for MLflow model '{model_name}'."
                    )
                latest = sorted(versions, key=lambda v: int(v.version))[-1]
                self.model_version = latest.tags.get("release_version", str(latest.version))

                downloaded = mlflow.artifacts.download_artifacts(
                    run_id=latest.run_id,
                    artifact_path=artifact_path,
                    dst_path=str(cache_dir),
                )
                return Path(downloaded)
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "MLflow bundle download attempt %d/4 failed: %s", attempt, exc
                )
                if attempt < 4:
                    time.sleep(5 * attempt)

        raise RuntimeError(
            f"Failed to download MLflow bundle '{model_name}' after 4 attempts: {last_err}"
        ) from last_err

    def _load_bundle(self) -> None:
        from tensorflow import keras

        def _strip_quant_cfg(obj: Any) -> Any:
            if isinstance(obj, dict):
                obj.pop("quantization_config", None)
                for v in obj.values():
                    _strip_quant_cfg(v)
            elif isinstance(obj, list):
                for item in obj:
                    _strip_quant_cfg(item)
            return obj

        def _load_keras_compat(model_path: Path):
            try:
                return keras.models.load_model(model_path, compile=False)
            except TypeError as exc:
                if "quantization_config" not in str(exc):
                    raise
                patched_path = model_path.with_name(f"{model_path.stem}_patched.keras")
                with zipfile.ZipFile(model_path, "r") as zin:
                    cfg_data = json.loads(zin.read("config.json").decode("utf-8"))
                    _strip_quant_cfg(cfg_data)
                    with zipfile.ZipFile(patched_path, "w", zipfile.ZIP_DEFLATED) as zout:
                        for item in zin.infolist():
                            if item.filename == "config.json":
                                zout.writestr(item, json.dumps(cfg_data).encode("utf-8"))
                            else:
                                zout.writestr(item, zin.read(item.filename))
                return keras.models.load_model(patched_path, compile=False)

        meta_path = self.bundle_dir / "metadata.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as fh:
                self.metadata = json.load(fh)
            self.n_folds = int(self.metadata.get("n_folds", self.n_folds))
            weights = self.metadata.get("weights", {})
            if "lgb" in weights and "multimodal_nn" in weights:
                self.lgbm_weight = float(weights["lgb"])
                self.nn_weight = float(weights["multimodal_nn"])

        loaded_folds: list[dict[str, Any]] = []
        for fold in range(1, self.n_folds + 1):
            scaler_path = self.bundle_dir / f"scaler_fold_{fold}.joblib"
            encoder_path = self.bundle_dir / f"encoder_fold_{fold}.joblib"
            lgb_path = self.bundle_dir / f"lgb_fold_{fold}.joblib"
            nn_path = self.bundle_dir / f"mm_nn_fold_{fold}.keras"

            for req in (scaler_path, encoder_path, lgb_path, nn_path):
                if not req.exists():
                    raise FileNotFoundError(f"Missing fold artifact: {req}")

            loaded_folds.append(
                {
                    "fold": fold,
                    "scaler": joblib.load(scaler_path),
                    "encoder": joblib.load(encoder_path),
                    "lgb": joblib.load(lgb_path),
                    "mm_nn": _load_keras_compat(nn_path),
                }
            )

        self.folds = loaded_folds
        logger.info(
            "Loaded %d-fold hybrid bundle from %s (weights: lgbm=%.2f, mm_nn=%.2f).",
            len(self.folds),
            self.bundle_dir,
            self.lgbm_weight,
            self.nn_weight,
        )

    def _get_vision_extractor(self) -> VisionExtractor:
        if self.vision_extractor is None:
            self.vision_extractor = VisionExtractor(cfg=self.cfg)
        return self.vision_extractor

    def predict(
        self,
        payload: dict[str, Any],
        images: Sequence[ImageInput] | None = None,
        vision_embedding: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """
        Run 5-fold hybrid valuation inference on a single property listing.

        Args:
            payload: Raw property tabular dictionary (`built_up_area`, `bedrooms`,
                     `property_age`, `lat`, `lng`, `category`, `city`, `district`).
            images: Optional list of paths, raw bytes, or PIL images for 3-stage vision auditing.
            vision_embedding: Optional precomputed `(1280,) float32` embedding (bypasses extractor).

        Returns:
            Dictionary with SAR predictions, confidence interval, price/sqm, and image audit stats.
        """
        df = prepare_single_listing(payload, cfg=self.cfg)
        built_up_area = float(df.iloc[0]["built_up_area"])

        if vision_embedding is not None:
            vis_vec = np.asarray(vision_embedding, dtype=np.float32).reshape(-1)
            if vis_vec.shape != (self.embedding_dim,):
                raise ValueError(
                    f"Expected vision_embedding shape ({self.embedding_dim},), got {vis_vec.shape}"
                )
            image_audit_summary = {
                "total_submitted": 0,
                "unreadable_or_corrupt": 0,
                "duplicates_removed": 0,
                "clip_rejected": 0,
                "valid_images_total": 0,
                "valid_images_used": 0,
                "clip_audit_enabled": False,
                "clip_audit_status": "precomputed_embedding",
                "per_image_results": [],
            }
        elif images:
            extractor = self._get_vision_extractor()
            inference_thresh = float(
                self.cfg["vision"].get("inference_clip_threshold", 0.48)
            )
            vis_vec, image_audit_summary = extractor.extract_from_sources(
                images, clip_threshold=inference_thresh
            )
        else:
            vis_vec = np.zeros(self.embedding_dim, dtype=np.float32)
            image_audit_summary = {
                "total_submitted": 0,
                "unreadable_or_corrupt": 0,
                "duplicates_removed": 0,
                "clip_rejected": 0,
                "valid_images_total": 0,
                "valid_images_used": 0,
                "clip_audit_enabled": bool(self.cfg["vision"].get("enable_clip_audit", True)),
                "clip_audit_status": "no_images_submitted",
                "per_image_results": [],
            }

        import tensorflow as tf

        X_vis = vis_vec.reshape(1, self.embedding_dim).astype(np.float32)
        x_vis_tensor = tf.convert_to_tensor(X_vis, dtype=tf.float32)

        lgb_fold_logs: list[float] = []
        nn_fold_logs: list[float] = []

        for fold_bundle in self.folds:
            X_num = fold_bundle["scaler"].transform(df[self.numeric_cols])
            X_cat = fold_bundle["encoder"].transform(df[self.cat_cols])
            X_tab = np.hstack([X_num, X_cat]).astype(np.float32)

            lgb_pred_log = float(fold_bundle["lgb"].predict(X_tab)[0])
            x_tab_tensor = tf.convert_to_tensor(X_tab, dtype=tf.float32)
            nn_pred_log = float(
                fold_bundle["mm_nn"]([x_tab_tensor, x_vis_tensor], training=False)
                .numpy()
                .reshape(-1)[0]
            )
            lgb_fold_logs.append(lgb_pred_log)
            nn_fold_logs.append(nn_pred_log)

        mean_lgb_log = float(np.mean(lgb_fold_logs))
        mean_nn_log = float(np.mean(nn_fold_logs))
        blended_log = self.lgbm_weight * mean_lgb_log + self.nn_weight * mean_nn_log

        predicted_price_sar = round(float(np.expm1(blended_log)), 2)
        lgbm_price_sar = round(float(np.expm1(mean_lgb_log)), 2)
        nn_price_sar = round(float(np.expm1(mean_nn_log)), 2)

        confidence_low_sar = round(
            predicted_price_sar * (1.0 - self.confidence_margin_pct), 2
        )
        confidence_high_sar = round(
            predicted_price_sar * (1.0 + self.confidence_margin_pct), 2
        )
        price_per_sqm = round(predicted_price_sar / built_up_area, 2)

        return {
            "predicted_price_sar": predicted_price_sar,
            "lgbm_price_sar": lgbm_price_sar,
            "nn_price_sar": nn_price_sar,
            "confidence_low_sar": confidence_low_sar,
            "confidence_high_sar": confidence_high_sar,
            "confidence_margin_pct": round(self.confidence_margin_pct * 100.0, 2),
            "price_per_sqm": price_per_sqm,
            "model_version": self.model_version,
            "n_folds": len(self.folds),
            "sanitized_features": df.iloc[0].to_dict(),
            "image_audit_summary": image_audit_summary,
        }
