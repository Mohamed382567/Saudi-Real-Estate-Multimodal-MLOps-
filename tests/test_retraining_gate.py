"""
Isolated unit tests for the continuous training trigger & Quality Gate (`src/training/retrain.py`).

Covers:
  - Cumulative threshold skipping (< 300 untrained listings exits cleanly without training)
  - Quality Gate evaluation (`OOF R² >= 0.63` AND `OOF MdAPE <= 10.5%`)
  - Quality Gate PASS: promotes artifacts atomically, registers model version, flips `trained: True`
  - Quality Gate FAIL: aborts promotion without overwriting existing production artifacts or flipping `trained: True`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from src.training.retrain import evaluate_quality_gate, run_retraining_pipeline


class _MockListingsCollection:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self.docs = list(docs)
        self.update_calls: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def count_documents(self, query: dict[str, Any]) -> int:
        return sum(1 for d in self.docs if all(d.get(k) == v for k, v in query.items()))

    def find(self, _query: dict[str, Any], _proj: dict[str, Any] | None = None):
        return list(self.docs)

    def update_many(self, filt: dict[str, Any], update: dict[str, Any]):
        self.update_calls.append((filt, update))
        target_ids = set(filt.get("property_id", {}).get("$in", []))
        modified = 0
        for d in self.docs:
            if d["property_id"] in target_ids and d.get("trained") is False:
                d["trained"] = update["$set"]["trained"]
                modified += 1
        res = MagicMock()
        res.modified_count = modified
        return res


class _MockDB:
    name = "saudi_real_estate_db"

    def __init__(self, col: _MockListingsCollection) -> None:
        self.col = col

    def __getitem__(self, _name: str) -> _MockListingsCollection:
        return self.col


def _make_sample_docs(n_total: int, n_untrained: int) -> list[dict[str, Any]]:
    docs = []
    for i in range(n_total):
        docs.append(
            {
                "property_id": 50000 + i,
                "price": 500000 + (i % 20) * 50000,
                "built_up_area": 120.0 + (i % 10) * 15.0,
                "category": "apartment" if i % 4 else "floor",
                "bedrooms": float(3 + (i % 3)),
                "city": "الرياض" if i % 2 == 0 else "جدة",
                "district": "النرجس" if i % 2 == 0 else "السلامة",
                "lat": 24.83 if i % 2 == 0 else 21.59,
                "lng": 46.63 if i % 2 == 0 else 39.15,
                "property_age": i % 5,
                "trained": i >= n_untrained,
                "vision_embedding": [0.1] * 1280,
            }
        )
    return docs


def test_evaluate_quality_gate_thresholds():
    passed, reasons = evaluate_quality_gate({"oof_r2": 0.6551, "oof_mdape": 9.21})
    assert passed is True and reasons == []

    # Exactly on boundary passes
    passed_edge, _ = evaluate_quality_gate({"oof_r2": 0.63, "oof_mdape": 10.5})
    assert passed_edge is True

    # Low R² fails
    passed_low_r2, r2_reasons = evaluate_quality_gate({"oof_r2": 0.6299, "oof_mdape": 9.0})
    assert passed_low_r2 is False and len(r2_reasons) == 1

    # High MdAPE fails
    passed_high_mdape, md_reasons = evaluate_quality_gate({"oof_r2": 0.68, "oof_mdape": 10.51})
    assert passed_high_mdape is False and len(md_reasons) == 1


def test_retrain_skips_when_below_300_threshold(tmp_path: Path):
    col = _MockListingsCollection(_make_sample_docs(n_total=50, n_untrained=42))
    db = _MockDB(col)
    trainer_mock = MagicMock()
    registrar_mock = MagicMock()

    with patch("src.training.retrain.get_isolated_mongodb", return_value=(MagicMock(), db)):
        res = run_retraining_pipeline(
            force=False,
            artifacts_dir=tmp_path / "bundle",
            trainer_fn=trainer_mock,
            registrar_fn=registrar_mock,
        )

    assert res["status"] == "skipped_below_threshold"
    assert res["untrained_count"] == 42
    assert res["threshold"] == 300
    assert res["promoted"] is False
    trainer_mock.assert_not_called()
    registrar_mock.assert_not_called()


def test_retrain_quality_gate_pass_promotes_and_flips_trained(tmp_path: Path):
    col = _MockListingsCollection(_make_sample_docs(n_total=40, n_untrained=10))
    db = _MockDB(col)
    bundle_target = tmp_path / "artifacts" / "hybrid_model_bundle"

    def _fake_trainer(_df, _x_vis, _cfg, staging_dir: Path):
        staging_dir.mkdir(parents=True, exist_ok=True)
        (staging_dir / "metadata.json").write_text(json.dumps({"version": "new"}), encoding="utf-8")
        return {"oof_r2": 0.6712, "oof_mdape": 8.95, "oof_mae_sar": 118000.0, "oof_mape": 12.9, "n_listings": 40}

    registrar_mock = MagicMock(
        return_value={"run_id": "run_123", "registry_version": "2", "release_version": "1.1"}
    )

    with patch("src.training.retrain.get_isolated_mongodb", return_value=(MagicMock(), db)):
        res = run_retraining_pipeline(
            force=True,
            artifacts_dir=bundle_target,
            trainer_fn=_fake_trainer,
            registrar_fn=registrar_mock,
        )

    assert res["status"] == "promoted"
    assert res["promoted"] is True
    assert (bundle_target / "metadata.json").exists()
    registrar_mock.assert_called_once()
    assert res["marked_trained_count"] == 10
    assert col.count_documents({"trained": False}) == 0


def test_retrain_quality_gate_fail_aborts_without_overwriting(tmp_path: Path):
    col = _MockListingsCollection(_make_sample_docs(n_total=40, n_untrained=10))
    db = _MockDB(col)

    # Pre-existing production artifact that MUST NOT be overwritten on gate failure
    bundle_target = tmp_path / "artifacts" / "hybrid_model_bundle"
    bundle_target.mkdir(parents=True, exist_ok=True)
    sentinel_file = bundle_target / "metadata.json"
    sentinel_file.write_text(json.dumps({"version": "existing_prod_v1.0"}), encoding="utf-8")

    def _failing_trainer(_df, _x_vis, _cfg, staging_dir: Path):
        staging_dir.mkdir(parents=True, exist_ok=True)
        (staging_dir / "metadata.json").write_text(json.dumps({"version": "bad_model"}), encoding="utf-8")
        return {"oof_r2": 0.58, "oof_mdape": 11.4, "oof_mae_sar": 165000.0, "oof_mape": 17.2, "n_listings": 40}

    registrar_mock = MagicMock()

    with patch("src.training.retrain.get_isolated_mongodb", return_value=(MagicMock(), db)):
        res = run_retraining_pipeline(
            force=True,
            artifacts_dir=bundle_target,
            trainer_fn=_failing_trainer,
            registrar_fn=registrar_mock,
        )

    assert res["status"] == "rejected_quality_gate"
    assert res["promoted"] is False
    assert len(res["fail_reasons"]) == 2
    registrar_mock.assert_not_called()
    # Existing production artifact remains untouched
    assert json.loads(sentinel_file.read_text(encoding="utf-8"))["version"] == "existing_prod_v1.0"
    # Newly ingested records remain trained=False
    assert col.count_documents({"trained": False}) == 10
    assert col.update_calls == []
