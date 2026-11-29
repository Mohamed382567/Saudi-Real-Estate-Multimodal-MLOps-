"""
Cloud Seeding Script for Saudi-Real-Estate-Multimodal-MLOps (Milestone 1).

1. Loads baseline 942-listing splits (train_df.pkl, val_df.pkl, test_df.pkl) and aligns them
   row-by-row with their 1280-dim float32 EfficientNetB0 embeddings from
   efficientnet_vision_features.npz.
2. Upserts all 942 documents into the isolated MongoDB database `saudi_real_estate_db`
   (`listings` collection) with a unique index on `property_id`, enforcing strict DB isolation.
3. Initializes DagsHub/MLflow tracking, logs baseline 5-fold metrics (`oof_r2: 0.6551`,
   `oof_mdape: 9.21`), uploads `hybrid_model_bundle` as an MLflow artifact, and registers
   it as version 1.0 in the MLflow Model Registry.

Usage:
    python scripts/seed_cloud.py
    python scripts/seed_cloud.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

REQUIRED_DB_NAME = "saudi_real_estate_db"
REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_and_align_baseline_data(cfg: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray]:
    """Load train/val/test DataFrames and verify 100% row-by-row alignment with vision NPZ."""
    feat_dir = REPO_ROOT / cfg["paths"]["extracted_features_dir"]
    npz_path = feat_dir / cfg["paths"]["vision_features_file"]
    if not npz_path.exists():
        # Support alternate naming if ever renamed
        alt_npz = feat_dir / "efficient_vision_features.npz"
        if alt_npz.exists():
            npz_path = alt_npz
        else:
            raise FileNotFoundError(f"Vision features NPZ not found at {npz_path}")

    train_df = pd.read_pickle(feat_dir / "train_df.pkl").copy()
    val_df = pd.read_pickle(feat_dir / "val_df.pkl").copy()
    test_df = pd.read_pickle(feat_dir / "test_df.pkl").copy()

    train_df["split_origin"] = "train"
    val_df["split_origin"] = "val"
    test_df["split_origin"] = "test"

    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    npz = np.load(npz_path, allow_pickle=True)
    X_full_vis = np.vstack(
        [npz["X_train_vis"], npz["X_val_vis"], npz["X_test_vis"]]
    ).astype(np.float32)
    y_full = np.concatenate([npz["y_train"], npz["y_val"], npz["y_test"]])

    # Strict alignment assertions
    expected_rows = 942
    expected_dim = int(cfg["vision"]["embedding_dim"])
    assert len(full_df) == expected_rows, f"Expected {expected_rows} rows, got {len(full_df)}"
    assert X_full_vis.shape == (expected_rows, expected_dim), (
        f"Expected vision matrix shape ({expected_rows}, {expected_dim}), got {X_full_vis.shape}"
    )
    assert len(y_full) == expected_rows, f"Expected {expected_rows} targets, got {len(y_full)}"
    assert full_df["property_id"].nunique() == expected_rows, (
        f"Expected {expected_rows} unique property_id values, got {full_df['property_id'].nunique()}"
    )
    max_target_diff = float(np.max(np.abs(full_df["log_price"].to_numpy() - y_full)))
    assert max_target_diff < 1e-9, (
        f"Row alignment mismatch between DataFrames and NPZ targets (max diff={max_target_diff})"
    )
    assert not np.isnan(X_full_vis).any(), "Vision embeddings contain NaN values."

    print(
        f"[OK] Aligned {len(full_df)} baseline listings with vision embeddings "
        f"{X_full_vis.shape} ({X_full_vis.dtype}), max |log_price - y| = {max_target_diff:.2e}"
    )
    return full_df, X_full_vis


def _parse_image_paths(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(p) for p in val]
    if isinstance(val, str):
        try:
            parsed = json.loads(val.replace("\\", ""))
            if isinstance(parsed, list):
                return [str(p) for p in parsed]
        except json.JSONDecodeError:
            return [val]
    return []


def build_mongodb_documents(
    full_df: pd.DataFrame, X_full_vis: np.ndarray
) -> list[dict[str, Any]]:
    """Serialize aligned tabular rows + 1280-dim float embeddings into MongoDB documents."""
    seeded_at = datetime.now(timezone.utc).isoformat()
    documents: list[dict[str, Any]] = []

    for idx, row in full_df.iterrows():
        embedding_list = [float(x) for x in X_full_vis[idx].tolist()]
        assert len(embedding_list) == 1280, f"Row {idx} embedding dim != 1280"

        doc = {
            "property_id": int(row["property_id"]),
            "price": int(row["price"]),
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
            "is_rega_licensed": bool(row["is_rega_licensed"]),
            "image_paths": _parse_image_paths(row["image_paths"]),
            "image_count": int(row["image_count"]),
            "split_origin": str(row["split_origin"]),
            "vision_embedding": embedding_list,
            "source": "baseline_942",
            "trained": True,
            "seeded_at": seeded_at,
        }
        documents.append(doc)

    return documents


def seed_mongodb(cfg: dict[str, Any], documents: list[dict[str, Any]]) -> None:
    """Upsert all 942 documents strictly inside `saudi_real_estate_db.listings`."""
    from pymongo import MongoClient, UpdateOne

    mongodb_uri = os.getenv("MONGODB_URI")
    if not mongodb_uri:
        raise EnvironmentError("Missing required environment variable: MONGODB_URI")

    configured_db_name = cfg["mongodb"]["database_name"]
    listings_collection_name = cfg["mongodb"]["listings_collection"]

    if configured_db_name != REQUIRED_DB_NAME:
        raise ValueError(
            f"CRITICAL ISOLATION VIOLATION: config database_name='{configured_db_name}' "
            f"does not match required '{REQUIRED_DB_NAME}'."
        )

    client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=15000)
    try:
        # Directly select ONLY the isolated database — NEVER list or inspect other databases
        db = client[REQUIRED_DB_NAME]

        # CRITICAL DATABASE ISOLATION ASSERTION (must pass before any write/index operation)
        assert db.name == "saudi_real_estate_db", (
            f"CRITICAL ISOLATION VIOLATION: Refusing to touch database '{db.name}'."
        )

        # Verify connectivity on the isolated database only
        db.command("ping")
        listings = db[listings_collection_name]

        # Enforce unique index on property_id
        assert db.name == "saudi_real_estate_db"
        index_name = listings.create_index("property_id", unique=True)
        print(f"[OK] Verified unique index '{index_name}' on {db.name}.{listings.name}")

        # Batched upserts to stay well within MongoDB's 16MB BSON command size limit
        batch_size = 100
        upserted_total = 0
        modified_total = 0
        matched_total = 0

        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            ops = [
                UpdateOne(
                    {"property_id": doc["property_id"]},
                    {"$set": doc},
                    upsert=True,
                )
                for doc in batch
            ]
            assert db.name == "saudi_real_estate_db"
            result = listings.bulk_write(ops, ordered=False)
            upserted_total += result.upserted_count
            modified_total += result.modified_count
            matched_total += result.matched_count

        baseline_count = listings.count_documents({"source": "baseline_942"})
        total_count = listings.count_documents({})
        sample_doc = listings.find_one(
            {"source": "baseline_942"},
            {"property_id": 1, "city": 1, "price": 1, "source": 1, "trained": 1, "vision_embedding": 1},
        )
        emb_len = len(sample_doc["vision_embedding"]) if sample_doc else 0

        print(
            f"[SUCCESS] MongoDB Seeding Complete ({db.name}.{listings.name}):\n"
            f"  - Upserted         : {upserted_total}\n"
            f"  - Matched/Modified : {matched_total}/{modified_total}\n"
            f"  - Baseline docs    : {baseline_count}\n"
            f"  - Total docs       : {total_count}\n"
            f"  - Sample check     : property_id={sample_doc['property_id']}, "
            f"embedding_dim={emb_len}, trained={sample_doc['trained']}"
        )
        assert baseline_count == 942, f"Expected 942 baseline docs, found {baseline_count}"
        assert emb_len == 1280, f"Expected 1280-dim vision_embedding, found {emb_len}"
    finally:
        client.close()


def seed_dagshub_mlflow(cfg: dict[str, Any]) -> None:
    """Log baseline 5-fold metrics & hybrid_model_bundle artifact to DagsHub MLflow and register v1.0."""
    import dagshub
    import dagshub.auth
    import mlflow
    from mlflow.tracking import MlflowClient

    owner = os.getenv("DAGSHUB_USER_OWNER")
    repo_name = os.getenv("DAGSHUB_REPO_NAME")
    token = os.getenv("DAGSHUB_USER_TOKEN")

    missing = [
        k
        for k, v in [
            ("DAGSHUB_USER_OWNER", owner),
            ("DAGSHUB_REPO_NAME", repo_name),
            ("DAGSHUB_USER_TOKEN", token),
        ]
        if not v
    ]
    if missing:
        raise EnvironmentError(f"Missing required DagsHub environment variables: {', '.join(missing)}")

    bundle_dir = REPO_ROOT / cfg["paths"]["hybrid_model_bundle_dir"]
    if not bundle_dir.exists() or not any(bundle_dir.iterdir()):
        raise FileNotFoundError(f"Hybrid model bundle directory not found or empty: {bundle_dir}")

    # Non-interactive DagsHub authentication via personal access token
    os.environ["MLFLOW_TRACKING_USERNAME"] = owner
    os.environ["MLFLOW_TRACKING_PASSWORD"] = token
    dagshub.auth.add_app_token(token)
    dagshub.init(repo_owner=owner, repo_name=repo_name, mlflow=True)

    experiment_name = cfg["mlflow"]["experiment_name"]
    registered_model_name = cfg["mlflow"]["registered_model_name"]
    artifact_path = cfg["mlflow"]["artifact_path"]
    version_label = str(cfg["mlflow"]["baseline_version_label"])

    mlflow.set_experiment(experiment_name)

    # Read saved bundle metadata.json for full auditability alongside benchmark OOF metrics
    bundle_meta_path = bundle_dir / "metadata.json"
    bundle_meta = {}
    if bundle_meta_path.exists():
        with bundle_meta_path.open("r", encoding="utf-8") as fh:
            bundle_meta = json.load(fh)

    with mlflow.start_run(run_name=f"baseline_v{version_label}_hybrid_5fold") as run:
        run_id = run.info.run_id
        print(f"[INFO] Started MLflow run: {run_id}")

        # Log parameters
        mlflow.log_params(
            {
                "model_type": "5fold_hybrid_lgbm_multimodal_nn",
                "n_folds": cfg["modeling"]["n_folds"],
                "n_listings": 942,
                "lgbm_weight": cfg["modeling"]["blend_weights"]["lgbm"],
                "multimodal_nn_weight": cfg["modeling"]["blend_weights"]["multimodal_nn"],
                "vision_backbone": cfg["vision"]["backbone"],
                "vision_embedding_dim": cfg["vision"]["embedding_dim"],
                "max_images_per_listing": cfg["vision"]["max_images_per_listing"],
                "numeric_features": ",".join(cfg["features"]["numeric_columns"]),
                "categorical_features": ",".join(cfg["features"]["categorical_columns"]),
                "version_label": version_label,
                "source": "baseline_942",
            }
        )

        # Log baseline 5-fold benchmark metrics
        metrics_to_log = {
            "oof_r2": float(cfg["mlflow"]["baseline_metrics"]["oof_r2"]),
            "oof_mdape": float(cfg["mlflow"]["baseline_metrics"]["oof_mdape"]),
            "oof_mae_sar": float(cfg["mlflow"]["baseline_metrics"]["oof_mae_sar"]),
            "oof_mape": float(cfg["mlflow"]["baseline_metrics"]["oof_mape"]),
        }
        if "oof_metrics" in bundle_meta:
            metrics_to_log.update(
                {
                    "bundle_oof_r2": float(bundle_meta["oof_metrics"]["r2_score"]),
                    "bundle_oof_mdape": float(bundle_meta["oof_metrics"]["mdape_pct"]),
                    "bundle_oof_mae_sar": float(bundle_meta["oof_metrics"]["mae_sar"]),
                    "bundle_oof_mape": float(bundle_meta["oof_metrics"]["mape_pct"]),
                }
            )
        mlflow.log_metrics(metrics_to_log)

        # Upload entire hybrid_model_bundle directory (21 files: 5 folds x 4 artifacts + metadata.json)
        bundle_files = sorted(p.name for p in bundle_dir.iterdir() if p.is_file())
        print(f"[INFO] Uploading {len(bundle_files)} files from {bundle_dir} to MLflow artifact '{artifact_path}'...")
        mlflow.log_artifacts(str(bundle_dir), artifact_path=artifact_path)

        mlflow.set_tags(
            {
                "release_version": version_label,
                "dataset_source": "baseline_942",
                "database": REQUIRED_DB_NAME,
            }
        )

        # Register in MLflow Model Registry
        model_uri = f"runs:/{run_id}/{artifact_path}"
        client = MlflowClient()
        try:
            mv = mlflow.register_model(model_uri=model_uri, name=registered_model_name)
        except Exception as reg_err:
            print(f"[WARN] mlflow.register_model raised {reg_err}; retrying via MlflowClient...")
            try:
                client.create_registered_model(registered_model_name)
            except Exception:
                pass  # Registered model may already exist
            artifact_uri = f"{run.info.artifact_uri}/{artifact_path}"
            mv = client.create_model_version(
                name=registered_model_name,
                source=artifact_uri,
                run_id=run_id,
            )

        client.set_model_version_tag(
            name=registered_model_name,
            version=str(mv.version),
            key="release_version",
            value=version_label,
        )
        client.set_model_version_tag(
            name=registered_model_name,
            version=str(mv.version),
            key="status",
            value="production_baseline",
        )
        try:
            client.set_registered_model_alias(
                name=registered_model_name,
                alias="production",
                version=str(mv.version),
            )
        except Exception:
            # Older MLflow servers may not support aliases; tags remain set
            pass

        print(
            f"[SUCCESS] DagsHub/MLflow Seeding Complete:\n"
            f"  - Tracking URI     : {mlflow.get_tracking_uri()}\n"
            f"  - Experiment       : {experiment_name}\n"
            f"  - Run ID           : {run_id}\n"
            f"  - Logged Metrics   : oof_r2={metrics_to_log['oof_r2']}, oof_mdape={metrics_to_log['oof_mdape']}\n"
            f"  - Registered Model : {registered_model_name} (registry version={mv.version}, release_version={version_label})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed MongoDB and DagsHub MLflow with baseline artifacts.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data alignment and document serialization locally without writing to cloud services.",
    )
    parser.add_argument(
        "--skip-mongo",
        action="store_true",
        help="Skip MongoDB seeding and only run DagsHub/MLflow seeding.",
    )
    parser.add_argument(
        "--skip-dagshub",
        action="store_true",
        help="Skip DagsHub/MLflow seeding and only run MongoDB seeding.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "config.yaml",
        help="Path to config.yaml",
    )
    args = parser.parse_args()

    # Load .env from repo root (override=False preserves shell environment variables)
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)

    cfg = load_config(args.config)
    full_df, X_full_vis = load_and_align_baseline_data(cfg)
    documents = build_mongodb_documents(full_df, X_full_vis)
    print(f"[OK] Prepared {len(documents)} MongoDB documents for '{REQUIRED_DB_NAME}.{cfg['mongodb']['listings_collection']}'.")

    if args.dry_run:
        bundle_dir = REPO_ROOT / cfg["paths"]["hybrid_model_bundle_dir"]
        bundle_files = sorted(p.name for p in bundle_dir.iterdir() if p.is_file())
        print(f"[DRY-RUN] Sample document keys: {list(documents[0].keys())}")
        print(f"[DRY-RUN] Hybrid model bundle ({len(bundle_files)} files): {bundle_files[:5]} ... {bundle_files[-2:]}")
        print("[DRY-RUN] Validation succeeded. Populate .env and run without --dry-run to seed cloud services.")
        return

    if not args.skip_mongo:
        seed_mongodb(cfg, documents)
    if not args.skip_dagshub:
        seed_dagshub_mlflow(cfg)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
