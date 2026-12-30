"""Phase 5 고도화 테스트: C-MAPSS 다중 조건, Sim-to-Real 강건 HOCBF, 3-DOF 이동 장애물, API 연동."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from physics.env import FactoryArmEnv
from physics.env_3d import FactoryArm3DEnv
from physics.safety_filter import CbfSafetyFilter, PdTaskSpaceController
from physics.safety_filter_3d import CbfSafetyFilter3D, Pd3DController

ROOT_DIR = Path(__file__).resolve().parents[1]
MULTI_DIR = ROOT_DIR / "data" / "processed" / "cmapss_all"


def test_multi_cmapss_engine_disjoint_and_finite():
    meta_path = MULTI_DIR / "metadata.json"
    if not meta_path.exists():
        pytest.skip("C-MAPSS FD001~FD004 전처리 데이터가 없습니다.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for sub in ("FD001", "FD002", "FD003", "FD004"):
        info = meta["subset_summary"][sub]
        assert set(info["train_units"]).isdisjoint(set(info["val_units"]))
        df_tr = pd.read_parquet(MULTI_DIR / sub / "train.parquet", columns=meta["feature_cols"])
        assert np.isfinite(df_tr.to_numpy(np.float64)).all()
    assert meta["unified_counts"]["test_last_engines"] == 707


def test_2d_dynamics_perturbation_and_robust_cbf():
    env = FactoryArmEnv(obstacle_enabled=True, scenario_mode="crossing")
    env.reset(
        seed=1003,
        options={"health_index": 0.45, "mass_scale": 1.2, "damping_scale": 0.8, "payload_mass_kg": 0.35},
    )
    assert env.mass_scale == pytest.approx(1.2)
    assert env.payload_mass_kg == pytest.approx(0.35)

    pd_ctrl = PdTaskSpaceController()
    cbf_std = CbfSafetyFilter(env.model, use_nominal_model=True, robust_disturbance_bound=0.0, extra_margin_m=0.0)
    cbf_rob = CbfSafetyFilter(env.model, use_nominal_model=True, robust_disturbance_bound=0.5, extra_margin_m=0.005)

    tau_nom = pd_ctrl.act_torque(env)
    tau_std, _ = cbf_std.filter_torque(env, tau_nom)
    tau_rob, info_rob = cbf_rob.filter_torque(env, tau_nom)
    assert tau_std.shape == (2,)
    assert tau_rob.shape == (2,)
    assert np.all(np.abs(tau_rob) <= env.tau_max + 1e-6)
    assert np.isfinite(info_rob["slack"])


def test_3d_moving_obstacle_cbf_prevents_intrusion():
    env = FactoryArm3DEnv(obstacle_enabled=True, moving_obstacle=True)
    pd3 = Pd3DController()
    cbf3 = CbfSafetyFilter3D(env.model, use_nominal_model=True)

    # seed=3004는 raw PD에서 이동 장애물 충돌이 발생하는 검증 시드
    env.reset(seed=3004, options={"health_index": 1.0, "obstacle_enabled": True, "moving_obstacle": True})
    raw_viol = 0
    for _ in range(env.max_steps):
        _, _, _, trunc, info = env.step_with_torque(pd3.act_torque(env))
        raw_viol += int(info["violated"])
        if trunc:
            break
    assert raw_viol > 0

    env.reset(seed=3004, options={"health_index": 1.0, "obstacle_enabled": True, "moving_obstacle": True})
    cbf_viol = 0
    for _ in range(env.max_steps):
        tau, _ = cbf3.filter_torque(env, pd3.act_torque(env))
        _, _, _, trunc, info = env.step_with_torque(tau)
        cbf_viol += int(info["violated"])
        if trunc:
            break
    assert cbf_viol == 0


def test_api_phase5_endpoints():
    with TestClient(app) as client:
        r2 = client.post(
            "/api/twin/simulate",
            json={
                "controller": "pd_ik_cbf",
                "seed": 1003,
                "health_index": 0.45,
                "obstacle_enabled": True,
                "mass_scale": 1.2,
                "damping_scale": 0.8,
                "robust_cbf": True,
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["mass_scale"] == pytest.approx(1.2)
        assert d2["robust_cbf"] is True
        assert d2["summary"]["violation_steps"] == 0

        r3 = client.post(
            "/api/twin/simulate-3d",
            json={
                "controller": "pd3d_cbf",
                "seed": 3004,
                "health_index": 1.0,
                "obstacle_enabled": True,
                "moving_obstacle": True,
                "robust_cbf": False,
            },
        )
        assert r3.status_code == 200
        d3 = r3.json()
        assert len(d3["frames"]) >= 10
        assert d3["summary"]["violation_steps"] == 0

        bench = client.get("/api/analytics/benchmarks")
        assert bench.status_code == 200
        b = bench.json()
        for key in ("phase5_cmapss_multi", "phase5_robustness", "phase5_3d_moving"):
            assert key in b

        # 다중 운전조건(FD002/FD004) 통합 ONNX RUL 추론
        engines = client.get("/api/pdm/sample-engines").json()
        multi_ids = [e["engine_id"] for e in engines if e.get("subset") in ("FD002", "FD004")]
        assert len(multi_ids) >= 2
        r_rul = client.post("/api/pdm/predict-rul", json={"engine_id": multi_ids[0], "degradation_shift": 0.0})
        assert r_rul.status_code == 200
        d_rul = r_rul.json()
        assert d_rul["subset"] in ("FD002", "FD004")
        assert d_rul["regimes"] == 6
        assert np.isfinite(d_rul["predicted_rul"])

def test_twin_fallback_transparency_and_3d_damping_scale(tmp_path: Path):
    from app.services.twin_service import TwinService

    empty_svc = TwinService(models_dir=tmp_path)
    r2 = empty_svc.simulate(
        controller="sac_dr_cbf",
        seed=1003,
        health_index=0.45,
        obstacle_enabled=True,
        mass_scale=1.2,
        damping_scale=0.8,
        robust_cbf=True,
    )
    assert r2["requested_controller"] == "sac_dr_cbf"
    assert r2["executed_controller"] == "pd_ik_cbf"
    assert r2["fallback_used"] is True
    assert r2["fallback_to_pd"] is True
    assert r2["fallback_reason"]
    assert r2["damping_scale"] == pytest.approx(0.8)

    r3 = empty_svc.simulate_3d(
        controller="sac3d_dr_cbf",
        seed=4006,
        health_index=0.45,
        obstacle_enabled=True,
        moving_obstacle=True,
        mass_scale=1.2,
        damping_scale=0.8,
        robust_cbf=True,
    )
    assert r3["requested_controller"] == "sac3d_dr_cbf"
    assert r3["executed_controller"] == "pd3d_cbf"
    assert r3["fallback_used"] is True
    assert r3["fallback_to_pd"] is True
    assert r3["fallback_reason"]
    assert r3["damping_scale"] == pytest.approx(0.8)
    assert r3["summary"]["violation_steps"] == 0


@pytest.mark.skipif(
    not (ROOT_DIR / "models" / "sac_dr_factory_arm.zip").is_file()
    or not (ROOT_DIR / "models" / "sac_arm3d.zip").is_file(),
    reason="학습된 2D DR SAC 또는 3D SAC 정책(.zip) 파일이 없습니다.",
)
def test_api_phase5_trained_rl_policies():
    with TestClient(app) as client:
        r_dr = client.post(
            "/api/twin/simulate",
            json={
                "controller": "sac_dr_cbf",
                "seed": 1003,
                "health_index": 0.45,
                "obstacle_enabled": True,
                "mass_scale": 1.2,
                "damping_scale": 1.2,
                "robust_cbf": True,
            },
        )
        assert r_dr.status_code == 200
        d_dr = r_dr.json()
        assert d_dr["fallback_used"] is False
        assert d_dr["executed_controller"] == "sac_dr_cbf"
        assert d_dr["summary"]["success"] is True
        assert d_dr["summary"]["violation_steps"] == 0

        r3_rob = client.post(
            "/api/twin/simulate-3d",
            json={
                "controller": "sac3d_cbf",
                "seed": 4006,
                "health_index": 0.45,
                "obstacle_enabled": True,
                "moving_obstacle": True,
                "mass_scale": 1.2,
                "damping_scale": 0.8,
                "robust_cbf": True,
            },
        )
        assert r3_rob.status_code == 200
        d3 = r3_rob.json()
        assert d3["fallback_used"] is False
        assert d3["executed_controller"] == "sac3d_cbf"
        assert d3["damping_scale"] == pytest.approx(0.8)
        assert d3["summary"]["success"] is True
        assert d3["summary"]["violation_steps"] == 0
