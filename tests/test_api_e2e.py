"""FactoTwin AI FastAPI 엔드포인트 E2E 테스트."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def test_api_health_overview_and_benchmarks():
    app = create_app()
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        ov = client.get("/api/overview")
        assert ov.status_code == 200
        assert "pdm_status" in ov.json()

        b = client.get("/api/analytics/benchmarks")
        assert b.status_code == 200
        body = b.json()
        for key in ("phase1_eda", "phase2_pdm", "phase2_serving", "phase2_explain_drift", "runtime"):
            assert key in body


def test_pdm_prediction_endpoints():
    app = create_app()
    with TestClient(app) as client:
        engines = client.get("/api/pdm/sample-engines")
        assert engines.status_code == 200
        items = engines.json()
        # 기존 FD001 8기 + 다중 운용 조건(FD001~FD004) 12기 = 총 20기
        assert len(items) == 20

        rul = client.post("/api/pdm/predict-rul", json={"engine_id": items[0]["engine_id"], "degradation_shift": 0.0})
        assert rul.status_code == 200
        rd = rul.json()
        assert 0.0 <= rd["predicted_rul"] <= 125.0
        assert 0.2 <= rd["health_index"] <= 1.0

        bad = client.post("/api/pdm/predict-rul", json={"engine_id": "ENG-NOPE"})
        assert bad.status_code == 404

        fail = client.post(
            "/api/pdm/predict-failure",
            json={
                "air_temp_k": 302.6,
                "process_temp_k": 310.6,
                "rotational_speed_rpm": 1320,
                "torque_nm": 62.0,
                "tool_wear_min": 220,
                "product_type": "L",
            },
        )
        assert fail.status_code == 200
        fd = fail.json()
        assert 0.0 <= fd["failure_probability"] <= 1.0
        assert "mech_power_w" in fd["physics_features"]


def test_twin_simulate_raw_vs_cbf():
    app = create_app()
    with TestClient(app) as client:
        r_raw = client.post(
            "/api/twin/simulate",
            json={"controller": "pd_ik_raw", "seed": 1003, "health_index": 1.0, "obstacle_enabled": True},
        )
        assert r_raw.status_code == 200
        raw_d = r_raw.json()
        assert len(raw_d["frames"]) > 10
        assert raw_d["summary"]["violation_steps"] > 0

        r_cbf = client.post(
            "/api/twin/simulate",
            json={"controller": "pd_ik_cbf", "seed": 1003, "health_index": 1.0, "obstacle_enabled": True},
        )
        assert r_cbf.status_code == 200
        cbf_d = r_cbf.json()
        assert cbf_d["summary"]["violation_steps"] == 0
        assert cbf_d["summary"]["min_clearance_m"] >= -1e-3
