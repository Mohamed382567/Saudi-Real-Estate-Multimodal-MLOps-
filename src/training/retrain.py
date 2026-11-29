"""
Continuous Training & Quality Gate Pipeline for Saudi-Real-Estate-Multimodal-MLOps.

Workflow:
  1. Queries isolated `saudi_real_estate_db.listings` (`assert db.name == "saudi_real_estate_db"`)
     for cumulative untrained records (`trained == False`).
  2. If untrained count < `retrain_new_listings_threshold` (300) and `--force` is not passed,
     logs progress (`X / 300 untrained listings accumulated`) and exits cleanly with code `0`.
  3. When triggered, loads all validated multimodal listings, applies `clean_tabular_dataframe()`,
     and runs fixed-hyperparameter 5-fold StratifiedKFold training (`LightGBM` + `Dual-Stream NN`
     with `EarlyStopping` & `ReduceLROnPlateau` — NO automated Optuna search in CI/CD).
  4. Computes 50/50 blended Out-Of-Fold (`OOF`) metrics (`R²`, `MdAPE`, `MAE`, `MAPE`).
  5. Enforces the Quality Gate (`OOF R² >= 0.63` AND `OOF MdAPE <= 10.5%`):
       - PASS: saves 5-fold artifacts to `artifacts/hybrid_model_bundle`, logs metrics & registers
               next release version (`v1.1`, `v1.2`, ...) in DagsHub MLflow, and flips
               `trained: True` on newly ingested records in `saudi_real_estate_db.listings`.
       - FAIL: aborts promotion without overwriting production artifacts or flipping `trained: True`.

Usage:
    python -m src.training.retrain
    python -m src.training.retrain --force
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config_loader import REPO_ROOT, get_isolated_mongodb, load_config, load_env
from src.features.cleaner import clean_tabular_dataframe

logger = logging.getLogger(__name__)


def evaluate_quality_gate(
    metrics: dict[str, float],
    cfg: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """
    Evaluate 5-fold OOF metrics against configured Quality Gate thresholds:
      - `oof_r2 >= min_oof_r2` (0.63)
      - `oof_mdape <= max_oof_mdape` (10.5%)
    """
    config = cfg or load_config()
    gate = config["retraining"]["quality_gate"]
    min_r2 = float(gate["min_oof_r2"])
    max_mdape = float(gate["max_oof_mdape"])

    reasons: list[str] = []
    oof_r2 = float(metrics["oof_r2"])
    oof_mdape = float(metrics["oof_mdape"])

    if oof_r2 < min_r2:
        reasons.append(f"OOF R² {oof_r2:.4f} < minimum gate {min_r2:.4f}")
    if oof_mdape > max_mdape:
        reasons.append(f"OOF MdAPE {oof_mdape:.2f}% > maximum gate {max_mdape:.2f}%")

    return len(reasons) == 0, reasons


def _build_multimodal_nn(
    tab_dim: int,
    vis_dim: int,
    bias_init: float,
    nn_cfg: dict[str, Any],
):
    import tensorflow as tf
    from tensorflow.keras import layers, models, regularizers

    l2_val = float(nn_cfg.get("l2_regularization", 1e-3))
    tab_u1, tab_u2 = [int(u) for u in nn_cfg.get("tabular_branch_units", [64, 32])]
    vis_u1, vis_u2 = [int(u) for u in nn_cfg.get("vision_branch_units", [64, 32])]
    fusion_u = int(nn_cfg.get("fusion_units", 32))
    branch_drop = float(nn_cfg.get("branch_dropout", 0.3))
    fusion_drop = float(nn_cfg.get("fusion_dropout", 0.2))
    lr = float(nn_cfg.get("learning_rate", 0.001))
    huber_delta = float(nn_cfg.get("huber_delta", 0.5))

    t_in = layers.Input(shape=(tab_dim,), name="tabular_input")
    x1 = layers.Dense(tab_u1, activation="relu", kernel_regularizer=regularizers.l2(l2_val))(t_in)
    x1 = layers.BatchNormalization()(x1)
    x1 = layers.Dropout(branch_drop)(x1)
    x1 = layers.Dense(tab_u2, activation="relu", kernel_regularizer=regularizers.l2(l2_val))(x1)

    v_in = layers.Input(shape=(vis_dim,), name="vision_input")
    x2 = layers.Dense(vis_u1, activation="relu", kernel_regularizer=regularizers.l2(l2_val))(v_in)
    x2 = layers.BatchNormalization()(x2)
    x2 = layers.Dropout(branch_drop)(x2)
    x2 = layers.Dense(vis_u2, activation="relu", kernel_regularizer=regularizers.l2(l2_val))(x2)

    c = layers.concatenate([x1, x2])
    x = layers.Dense(fusion_u, activation="relu")(c)
    x = layers.Dropout(fusion_drop)(x)
    out = layers.Dense(
        1,
        activation="linear",
        bias_initializer=tf.keras.initializers.Constant(bias_init),
        name="price_prediction",
    )(x)

    model = models.Model(inputs=[t_in, v_in], outputs=out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.Huber(delta=huber_delta),
    )
    return model


def train_5fold_hybrid_ensemble(
    df: pd.DataFrame,
    X_vis: np.ndarray,
    cfg: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """
    Train fixed-hyperparameter 5-fold StratifiedKFold Hybrid Ensemble (LightGBM + Dual-Stream NN),
    save fold artifacts into `output_dir`, and return blended 50/50 OOF metrics.
    """
    import tensorflow as tf
    from lightgbm import LGBMRegressor

    seed = int(cfg["project"].get("random_state", 42))
    tf.keras.utils.set_random_seed(seed)

    mod_cfg = cfg["modeling"]
    lgb_cfg = mod_cfg["lightgbm"]
    nn_cfg = mod_cfg["multimodal_nn"]

    n_folds = int(mod_cfg["n_folds"])
    n_bins = int(mod_cfg.get("stratify_price_bins", 5))
    inner_val = float(mod_cfg.get("inner_val_size", 0.12))
    w_lgb = float(mod_cfg["blend_weights"]["lgbm"])
    w_nn = float(mod_cfg["blend_weights"]["multimodal_nn"])

    numeric_cols = list(cfg["features"]["numeric_columns"])
    cat_cols = list(cfg["features"]["categorical_columns"])

    y_full = df["log_price"].to_numpy(dtype=np.float64)
    X_full_vis = np.asarray(X_vis, dtype=np.float32)

    price_bins = pd.qcut(y_full, q=n_bins, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    oof_lgb = np.zeros(len(df), dtype=np.float64)
    oof_mm_nn = np.zeros(len(df), dtype=np.float64)

    output_dir.mkdir(parents=True, exist_ok=True)

    for fold, (tr_idx, te_idx) in enumerate(skf.split(df, price_bins), 1):
        scaler = RobustScaler()
        X_tr_num = scaler.fit_transform(df.iloc[tr_idx][numeric_cols])
        X_te_num = scaler.transform(df.iloc[te_idx][numeric_cols])

        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        X_tr_cat = encoder.fit_transform(df.iloc[tr_idx][cat_cols])
        X_te_cat = encoder.transform(df.iloc[te_idx][cat_cols])

        X_tr_tab = np.hstack([X_tr_num, X_tr_cat]).astype(np.float32)
        X_te_tab = np.hstack([X_te_num, X_te_cat]).astype(np.float32)
        X_tr_vis = X_full_vis[tr_idx]
        X_te_vis = X_full_vis[te_idx]
        y_tr = y_full[tr_idx]

        # Fixed tuned LightGBM hyperparameters from config (no Optuna in CI/CD)
        lgb = LGBMRegressor(
            objective=lgb_cfg["objective"],
            alpha=float(lgb_cfg["alpha"]),
            n_estimators=int(lgb_cfg["n_estimators"]),
            learning_rate=float(lgb_cfg["learning_rate"]),
            num_leaves=int(lgb_cfg["num_leaves"]),
            subsample=float(lgb_cfg["subsample"]),
            colsample_bytree=float(lgb_cfg["colsample_bytree"]),
            random_state=int(lgb_cfg.get("random_state", seed)),
            verbose=-1,
        )
        lgb.fit(X_tr_tab, y_tr)
        oof_lgb[te_idx] = lgb.predict(X_te_tab)

        # Dual-Stream Multimodal NN with stratified inner validation split
        tr_bins = pd.qcut(y_tr, q=min(n_bins, max(2, len(y_tr) // 10)), labels=False, duplicates="drop")
        sss = StratifiedShuffleSplit(n_splits=1, test_size=inner_val, random_state=seed + fold)
        sub_tr, sub_va = next(sss.split(X_tr_tab, tr_bins))

        mm_nn = _build_multimodal_nn(
            tab_dim=X_tr_tab.shape[1],
            vis_dim=X_tr_vis.shape[1],
            bias_init=float(np.mean(y_tr[sub_tr])),
            nn_cfg=nn_cfg,
        )
        mm_nn.fit(
            [X_tr_tab[sub_tr], X_tr_vis[sub_tr]],
            y_tr[sub_tr],
            validation_data=([X_tr_tab[sub_va], X_tr_vis[sub_va]], y_tr[sub_va]),
            epochs=int(nn_cfg.get("epochs", 140)),
            batch_size=int(nn_cfg.get("batch_size", 32)),
            verbose=0,
            callbacks=[
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=float(nn_cfg.get("reduce_lr_factor", 0.5)),
                    patience=int(nn_cfg.get("reduce_lr_patience", 6)),
                    min_lr=float(nn_cfg.get("min_lr", 1e-5)),
                    verbose=0,
                ),
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=int(nn_cfg.get("early_stopping_patience", 15)),
                    start_from_epoch=int(nn_cfg.get("early_stopping_start_from_epoch", 25)),
                    restore_best_weights=True,
                    verbose=0,
                ),
            ],
        )
        oof_mm_nn[te_idx] = (
            mm_nn([tf.convert_to_tensor(X_te_tab), tf.convert_to_tensor(X_te_vis)], training=False)
            .numpy()
            .reshape(-1)
        )

        joblib.dump(scaler, output_dir / f"scaler_fold_{fold}.joblib")
        joblib.dump(encoder, output_dir / f"encoder_fold_{fold}.joblib")
        joblib.dump(lgb, output_dir / f"lgb_fold_{fold}.joblib")
        mm_nn.save(output_dir / f"mm_nn_fold_{fold}.keras")
        logger.info("Completed fold %d/%d.", fold, n_folds)

    oof_hybrid = w_lgb * oof_lgb + w_nn * oof_mm_nn
    y_true_sar = np.expm1(y_full)
    y_pred_sar = np.expm1(oof_hybrid)
    ape = np.abs((y_true_sar - y_pred_sar) / y_true_sar) * 100.0

    metrics = {
        "oof_r2": round(float(r2_score(y_true_sar, y_pred_sar)), 4),
        "oof_mdape": round(float(np.median(ape)), 2),
        "oof_mae_sar": round(float(mean_absolute_error(y_true_sar, y_pred_sar)), 2),
        "oof_mape": round(float(mean_absolute_percentage_error(y_true_sar, y_pred_sar) * 100.0), 2),
        "n_listings": int(len(df)),
    }

    metadata = {
        "n_folds": n_folds,
        "weights": {"lgb": w_lgb, "multimodal_nn": w_nn},
        "numeric_cols": numeric_cols,
        "cat_cols": cat_cols,
        "oof_metrics": {
            "mae_sar": metrics["oof_mae_sar"],
            "mape_pct": metrics["oof_mape"],
            "mdape_pct": metrics["oof_mdape"],
            "r2_score": metrics["oof_r2"],
        },
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=2)

    return metrics


def _next_release_version_label(existing_versions: list[Any]) -> str:
    """Compute next semantic minor label (`1.1`, `1.2`, ...) from existing registry versions."""
    max_minor = 0
    for mv in existing_versions:
        tag = (getattr(mv, "tags", None) or {}).get("release_version", "")
        if tag.startswith("1."):
            try:
                max_minor = max(max_minor, int(tag.split(".", 1)[1]))
            except ValueError:
                pass
        else:
            try:
                max_minor = max(max_minor, max(0, int(mv.version) - 1))
            except (TypeError, ValueError):
                pass
    return f"1.{max_minor + 1}"


def register_bundle_in_dagshub(
    bundle_dir: Path,
    metrics: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Upload promoted bundle to DagsHub MLflow and register new version (`v1.1`, `v1.2`, ...)."""
    import dagshub
    import dagshub.auth
    import mlflow
    from mlflow.tracking import MlflowClient

    load_env()
    owner = os.getenv("DAGSHUB_USER_OWNER") or os.getenv("DAGSHUB_USERNAME")
    repo_name = os.getenv("DAGSHUB_REPO_NAME") or "Saudi-Real-Estate-Multimodal-MLOps"
    token = os.getenv("DAGSHUB_USER_TOKEN") or os.getenv("DAGSHUB_TOKEN")

    if not all([owner, repo_name, token]):
        raise EnvironmentError(
            "Missing DagsHub credentials (set DAGSHUB_USER_OWNER/DAGSHUB_USERNAME and DAGSHUB_USER_TOKEN/DAGSHUB_TOKEN)."
        )

    os.environ["MLFLOW_TRACKING_USERNAME"] = owner
    os.environ["MLFLOW_TRACKING_PASSWORD"] = token
    dagshub.auth.add_app_token(token)
    dagshub.init(repo_owner=owner, repo_name=repo_name, mlflow=True)

    experiment_name = cfg["mlflow"]["experiment_name"]
    registered_model_name = cfg["mlflow"]["registered_model_name"]
    artifact_path = cfg["mlflow"]["artifact_path"]

    mlflow.set_experiment(experiment_name)
    client = MlflowClient()
    try:
        existing_versions = list(client.search_model_versions(f"name='{registered_model_name}'"))
    except Exception:
        existing_versions = []
    release_label = _next_release_version_label(existing_versions)

    with mlflow.start_run(run_name=f"retrain_v{release_label}_hybrid_5fold") as run:
        run_id = run.info.run_id
        mlflow.log_params(
            {
                "model_type": "5fold_hybrid_lgbm_multimodal_nn",
                "n_folds": cfg["modeling"]["n_folds"],
                "n_listings": metrics["n_listings"],
                "lgbm_weight": cfg["modeling"]["blend_weights"]["lgbm"],
                "multimodal_nn_weight": cfg["modeling"]["blend_weights"]["multimodal_nn"],
                "release_version": release_label,
                "hyperparameter_mode": "fixed_config",
            }
        )
        mlflow.log_metrics(
            {
                "oof_r2": float(metrics["oof_r2"]),
                "oof_mdape": float(metrics["oof_mdape"]),
                "oof_mae_sar": float(metrics["oof_mae_sar"]),
                "oof_mape": float(metrics["oof_mape"]),
            }
        )
        mlflow.log_artifacts(str(bundle_dir), artifact_path=artifact_path)

        model_uri = f"runs:/{run_id}/{artifact_path}"
        try:
            mv = mlflow.register_model(model_uri=model_uri, name=registered_model_name)
        except Exception:
            try:
                client.create_registered_model(registered_model_name)
            except Exception:
                pass
            mv = client.create_model_version(
                name=registered_model_name,
                source=f"{run.info.artifact_uri}/{artifact_path}",
                run_id=run_id,
            )

        client.set_model_version_tag(
            name=registered_model_name,
            version=str(mv.version),
            key="release_version",
            value=release_label,
        )
        client.set_model_version_tag(
            name=registered_model_name,
            version=str(mv.version),
            key="status",
            value="production_promoted",
        )
        return {
            "run_id": run_id,
            "registry_version": str(mv.version),
            "release_version": release_label,
        }


def run_retraining_pipeline(
    force: bool = False,
    cfg: dict[str, Any] | None = None,
    artifacts_dir: Path | None = None,
    trainer_fn=None,
    registrar_fn=None,
) -> dict[str, Any]:
    """
    Execute cumulative threshold check, 5-fold hybrid retraining, Quality Gate validation,
    atomic artifact promotion, DagsHub MLflow registration, and MongoDB `trained: True` flip.
    """
    config = cfg or load_config()
    threshold = int(config["retraining"]["retrain_new_listings_threshold"])
    target_bundle_dir = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else REPO_ROOT / "artifacts" / "hybrid_model_bundle"
    )
    train_callable = trainer_fn or train_5fold_hybrid_ensemble
    register_callable = registrar_fn or register_bundle_in_dagshub

    client = None
    try:
        client, db = get_isolated_mongodb(config, timeout_ms=15000)
        assert db.name == "saudi_real_estate_db"
        listings_col = db[config["mongodb"]["listings_collection"]]

        untrained_count = int(listings_col.count_documents({"trained": False}))
        if untrained_count < threshold and not force:
            msg = f"{untrained_count} / {threshold} untrained listings accumulated. Skipping retraining."
            print(f"[SKIP] {msg}")
            return {
                "status": "skipped_below_threshold",
                "untrained_count": untrained_count,
                "threshold": threshold,
                "promoted": False,
            }

        print(
            f"[TRIGGER] Retraining triggered (untrained={untrained_count}, threshold={threshold}, force={force})."
        )

        # Load all validated multimodal listings from isolated DB
        cursor = listings_col.find(
            {"vision_embedding": {"$exists": True, "$type": "array"}},
            {
                "_id": 0,
                "property_id": 1,
                "price": 1,
                "built_up_area": 1,
                "category": 1,
                "bedrooms": 1,
                "city": 1,
                "district": 1,
                "lat": 1,
                "lng": 1,
                "property_age": 1,
                "trained": 1,
                "vision_embedding": 1,
            },
        )
        docs = list(cursor)
    finally:
        if client is not None:
            client.close()

    expected_dim = int(config["vision"]["embedding_dim"])
    valid_docs = [
        d for d in docs if isinstance(d.get("vision_embedding"), list) and len(d["vision_embedding"]) == expected_dim
    ]
    if len(valid_docs) < 25:
        raise ValueError(f"Insufficient validated multimodal listings for 5-fold CV ({len(valid_docs)} found).")

    raw_df = pd.DataFrame([{k: v for k, v in d.items() if k != "vision_embedding"} for d in valid_docs])
    emb_by_id = {int(d["property_id"]): np.asarray(d["vision_embedding"], dtype=np.float32) for d in valid_docs}

    cleaned_df = clean_tabular_dataframe(raw_df, cfg=config)
    X_vis = np.vstack([emb_by_id[int(pid)] for pid in cleaned_df["property_id"].tolist()]).astype(np.float32)
    untrained_ids = [
        int(pid)
        for pid, is_tr in zip(cleaned_df["property_id"].tolist(), cleaned_df.get("trained", [True] * len(cleaned_df)))
        if not bool(is_tr)
    ]

    # Train into an isolated staging temp dir first so production artifacts are NEVER overwritten on gate failure
    with tempfile.TemporaryDirectory(prefix="retrain_staging_") as tmp_dir:
        staging_dir = Path(tmp_dir) / "hybrid_model_bundle"
        metrics = train_callable(cleaned_df, X_vis, config, staging_dir)

        passed, fail_reasons = evaluate_quality_gate(metrics, cfg=config)
        if not passed:
            print(
                f"[GATE FAILED] Aborting promotion. Reasons: {'; '.join(fail_reasons)} | Metrics: {metrics}"
            )
            return {
                "status": "rejected_quality_gate",
                "untrained_count": untrained_count,
                "threshold": threshold,
                "metrics": metrics,
                "fail_reasons": fail_reasons,
                "promoted": False,
            }

        # Quality Gate PASSED -> promote artifacts atomically
        target_bundle_dir.parent.mkdir(parents=True, exist_ok=True)
        if target_bundle_dir.exists():
            shutil.rmtree(target_bundle_dir)
        shutil.copytree(staging_dir, target_bundle_dir)

    reg_info = register_callable(target_bundle_dir, metrics, config)

    # Mark newly ingested listings as trained=True strictly inside saudi_real_estate_db
    marked_trained = 0
    if untrained_ids:
        client = None
        try:
            client, db = get_isolated_mongodb(config, timeout_ms=15000)
            assert db.name == "saudi_real_estate_db", (
                f"CRITICAL ISOLATION VIOLATION: Refusing to update database '{db.name}'."
            )
            listings_col = db[config["mongodb"]["listings_collection"]]
            upd = listings_col.update_many(
                {"property_id": {"$in": untrained_ids}, "trained": False},
                {"$set": {"trained": True}},
            )
            marked_trained = int(upd.modified_count)
        finally:
            if client is not None:
                client.close()

    result = {
        "status": "promoted",
        "untrained_count": untrained_count,
        "threshold": threshold,
        "metrics": metrics,
        "registration": reg_info,
        "artifacts_dir": str(target_bundle_dir),
        "marked_trained_count": marked_trained,
        "promoted": True,
    }
    print(f"[PROMOTED] {result}")
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(
        description="Continuous 5-fold hybrid retraining pipeline with Quality Gate."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force retraining even if cumulative untrained listings < 300.",
    )
    args = parser.parse_args()

    result = run_retraining_pipeline(force=args.force)
    # Exit cleanly (code 0) both when skipped below threshold and when promoted;
    # exit non-zero only on unexpected exceptions (gate rejection is a safe non-promotion state).
    logger.info("Retraining pipeline finished with status=%s", result["status"])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] Retraining pipeline failed: {exc}", file=sys.stderr)
        sys.exit(1)
