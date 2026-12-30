"""Phase 7 검증 테스트: C-MAPSS 5-Fold OOF, Scania APS, MetroPT-3 아티팩트 및 API 연동."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.main import app

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "docs" / "artifacts"


def test_phase7_artifacts_integrity():
    kf_path = ARTIFACTS_DIR / "phase7_cmapss_kfold_benchmark.json"
    sc_path = ARTIFACTS_DIR / "phase7_scania_aps_benchmark.json"
    mp_path = ARTIFACTS_DIR / "phase7_metropt3_benchmark.json"

    if kf_path.is_file():
        kf = json.loads(kf_path.read_text(encoding="utf-8"))
        for sub in ("FD001", "FD002", "FD003", "FD004"):
            assert sub in kf["subsets"]
            models = kf["subsets"][sub]["models"]
            assert len(models) >= 4
            for m in models:
                assert np.isfinite(m["oof_rmse"])
                assert np.isfinite(m["test_rmse"])
        assert "unified_all" in kf
        for m in kf["unified_all"]["models"]:
            assert np.isfinite(m["oof_rmse"])
            assert np.isfinite(m["test_rmse"])

    if sc_path.is_file():
        sc = json.loads(sc_path.read_text(encoding="utf-8"))
        assert sc["dataset"]["train_rows"] == 60_000
        assert sc["dataset"]["test_rows"] == 16_000
        assert sc["onnx_serving"]["parity_passed"] is True
        assert sc["onnx_serving"]["max_abs_diff_vs_native"] < 1e-2
        assert len(sc["global_top_10_shap"]) == 10
        assert any(m["model"] == sc["best_overall_model"] for m in sc["models"])

    if mp_path.is_file():
        mp = json.loads(mp_path.read_text(encoding="utf-8"))
        assert mp["dataset"]["raw_rows"] > 1_500_000
        assert mp["onnx_serving"]["parity_passed"] is True
        assert mp["onnx_serving"]["max_abs_diff_vs_native"] < 1e-2
        assert len(mp["seasonal_drift_psi"]) >= 10


def test_api_phase7_scania_and_sac3d_dr():
    with TestClient(app) as client:
        bench = client.get("/api/analytics/benchmarks")
        assert bench.status_code == 200
        b = bench.json()
        for key in ("phase7_cmapss_kfold", "phase7_scania_aps", "phase7_metropt3"):
            assert key in b

        samples_res = client.get("/api/pdm/scania-samples")
        assert samples_res.status_code == 200
        samples = samples_res.json()
        if samples:
            assert len(samples) == 12
            tid = samples[0]["truck_id"]
            pred_res = client.post("/api/pdm/predict-scania", json={"truck_id": tid})
            assert pred_res.status_code == 200
            pred = pred_res.json()
            assert pred["truck_id"] == tid
            assert 0.0 <= pred["failure_probability"] <= 1.0
            assert pred["decision"] in ("NORMAL", "INSPECT", "STOP")
            assert len(pred["top_sensors"]) >= 3

            miss = client.post("/api/pdm/predict-scania", json={"truck_id": "SCN-UNKNOWN"})
            assert miss.status_code == 404

        r3_dr = client.post(
            "/api/twin/simulate-3d",
            json={
                "controller": "sac3d_dr_cbf",
                "seed": 4006,
                "health_index": 0.45,
                "obstacle_enabled": True,
                "moving_obstacle": True,
                "mass_scale": 1.2,
                "damping_scale": 0.8,
                "robust_cbf": True,
            },
        )
        assert r3_dr.status_code == 200
        d3 = r3_dr.json()
        assert d3["requested_controller"] == "sac3d_dr_cbf"
        assert d3["damping_scale"] == 0.8
        assert d3["summary"]["violation_steps"] == 0


def test_phase7_trained_sac3d_dr_policy():
    import pytest

    if not (ROOT_DIR / "models" / "sac_arm3d_dr.zip").is_file():
        pytest.skip("학습된 3D DR SAC 정책(models/sac_arm3d_dr.zip) 파일이 없습니다.")
    with TestClient(app) as client:
        res = client.post(
            "/api/twin/simulate-3d",
            json={
                "controller": "sac3d_dr_cbf",
                "seed": 4006,
                "health_index": 0.45,
                "obstacle_enabled": True,
                "moving_obstacle": True,
                "mass_scale": 1.2,
                "damping_scale": 0.8,
                "robust_cbf": True,
            },
        )
        assert res.status_code == 200
        d3 = res.json()
        assert d3["fallback_used"] is False
        assert d3["executed_controller"] == "sac3d_dr_cbf"
        assert d3["summary"]["success"] is True
        assert d3["summary"]["violation_steps"] == 0
