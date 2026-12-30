"""FactoTwin AI REST API 라우터."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from app.config import ARTIFACTS_DIR
from app.schemas import (
    FailurePredictIn,
    FailurePredictOut,
    RulPredictIn,
    RulPredictOut,
    ScaniaPredictIn,
    ScaniaPredictOut,
    Twin3DSimulateIn,
    TwinSimulateIn,
)

router = APIRouter(prefix="/api")


def _load_json(name: str) -> dict[str, Any] | None:
    path = ARTIFACTS_DIR / name
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/health")
def health(request: Request) -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "factotwin-ai",
        "pdm": request.app.state.pdm_service.status(),
        "twin": request.app.state.twin_service.status(),
    }


@router.get("/overview")
def overview(request: Request) -> dict[str, Any]:
    pdm_bench = _load_json("phase2_pdm_benchmark.json")
    phys_bench = _load_json("phase3_physical_ai_benchmark.json")
    return {
        "pdm_status": request.app.state.pdm_service.status(),
        "twin_status": request.app.state.twin_service.status(),
        "cmapss_winner": pdm_bench["tracks"]["cmapss_fd001_rul"]["best_model"] if pdm_bench else None,
        "ai4i_winner": pdm_bench["tracks"]["ai4i2020_failure"]["best_model"] if pdm_bench else None,
        "selected_controller": phys_bench["selected_controller"] if phys_bench else None,
    }


@router.get("/pdm/sample-engines")
def list_sample_engines(request: Request) -> list[dict[str, Any]]:
    return request.app.state.pdm_service.list_sample_engines()


@router.post("/pdm/predict-rul", response_model=RulPredictOut)
def predict_rul(body: RulPredictIn, request: Request) -> dict[str, Any]:
    try:
        return request.app.state.pdm_service.predict_rul(
            engine_id=body.engine_id,
            degradation_shift=body.degradation_shift,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/pdm/predict-failure", response_model=FailurePredictOut)
def predict_failure(body: FailurePredictIn, request: Request) -> dict[str, Any]:
    return request.app.state.pdm_service.predict_failure(
        air_temp_k=body.air_temp_k,
        process_temp_k=body.process_temp_k,
        rotational_speed_rpm=body.rotational_speed_rpm,
        torque_nm=body.torque_nm,
        tool_wear_min=body.tool_wear_min,
        product_type=body.product_type,
    )


@router.get("/pdm/scania-samples")
def list_scania_samples(request: Request) -> list[dict[str, Any]]:
    return request.app.state.pdm_service.list_scania_samples()


@router.post("/pdm/predict-scania", response_model=ScaniaPredictOut)
def predict_scania(body: ScaniaPredictIn, request: Request) -> dict[str, Any]:
    try:
        return request.app.state.pdm_service.predict_scania(truck_id=body.truck_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/twin/simulate")
def simulate_twin(body: TwinSimulateIn, request: Request) -> dict[str, Any]:
    return request.app.state.twin_service.simulate(
        controller=body.controller,
        seed=body.seed,
        health_index=body.health_index,
        obstacle_enabled=body.obstacle_enabled,
        mass_scale=body.mass_scale,
        damping_scale=body.damping_scale,
        robust_cbf=body.robust_cbf,
    )


@router.post("/twin/simulate-3d")
def simulate_twin_3d(body: Twin3DSimulateIn, request: Request) -> dict[str, Any]:
    return request.app.state.twin_service.simulate_3d(
        controller=body.controller,
        seed=body.seed,
        health_index=body.health_index,
        obstacle_enabled=body.obstacle_enabled,
        moving_obstacle=body.moving_obstacle,
        mass_scale=body.mass_scale,
        damping_scale=body.damping_scale,
        robust_cbf=body.robust_cbf,
    )


@router.get("/analytics/benchmarks")
def get_benchmarks(request: Request) -> dict[str, Any]:
    return {
        "phase1_eda": _load_json("phase1_eda_metrics.json"),
        "phase2_pdm": _load_json("phase2_pdm_benchmark.json"),
        "phase2_serving": _load_json("phase2_serving_benchmark.json"),
        "phase2_explain_drift": _load_json("phase2_explain_and_drift.json"),
        "phase3_physical_ai": _load_json("phase3_physical_ai_benchmark.json"),
        "phase5_cmapss_multi": _load_json("phase5_cmapss_multi_benchmark.json"),
        "phase5_robustness": _load_json("phase5_robustness_benchmark.json"),
        "phase5_3d_moving": _load_json("phase5_3d_moving_benchmark.json"),
        "phase7_cmapss_kfold": _load_json("phase7_cmapss_kfold_benchmark.json"),
        "phase7_scania_aps": _load_json("phase7_scania_aps_benchmark.json"),
        "phase7_metropt3": _load_json("phase7_metropt3_benchmark.json"),
        "runtime": {
            "pdm": request.app.state.pdm_service.status(),
            "twin": request.app.state.twin_service.status(),
        },
    }
