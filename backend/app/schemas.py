"""FactoTwin AI Pydantic v2 요청/응답 스키마."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RulPredictIn(BaseModel):
    engine_id: str = "ENG-031"
    # 미세 센서 열화/회복 시뮬레이션용 오프셋 (기본 0.0)
    degradation_shift: float = Field(default=0.0, ge=-0.8, le=0.8)


class RulPredictOut(BaseModel):
    engine_id: str
    subset: str = "FD001"
    regimes: int = 1
    regime_id: int = 0
    observed_cycle: int
    true_rul: float
    predicted_rul: float
    health_index: float
    risk_level: str
    recommended_action: str
    runtime: str
    inference_latency_ms: float


class FailurePredictIn(BaseModel):
    air_temp_k: float = Field(default=300.0, ge=290.0, le=310.0)
    process_temp_k: float = Field(default=310.0, ge=300.0, le=320.0)
    rotational_speed_rpm: float = Field(default=1500.0, ge=1100.0, le=2900.0)
    torque_nm: float = Field(default=40.0, ge=3.0, le=80.0)
    tool_wear_min: float = Field(default=80.0, ge=0.0, le=260.0)
    product_type: Literal["L", "M", "H"] = "M"


class FailurePredictOut(BaseModel):
    failure_probability: float
    decision: str
    risk_level: str
    threshold_inspect: float
    threshold_stop: float
    physics_features: dict[str, float]
    runtime: str
    inference_latency_ms: float


class ScaniaPredictIn(BaseModel):
    truck_id: str = "SCN-00001"


class ScaniaPredictOut(BaseModel):
    truck_id: str
    group_tag: str
    true_label: int
    missing_ratio: float
    model_name: str
    calibrator_method: str
    raw_probability: float
    failure_probability: float
    threshold_cost: float
    decision: str
    risk_level: str
    top_sensors: list[dict[str, float | str]]
    runtime: str
    inference_latency_ms: float


ControllerName = Literal[
    "pd_ik_raw",
    "pd_ik_cbf",
    "ppo_raw",
    "ppo_cbf",
    "ppo_inloop_cbf",
    "sac_raw",
    "sac_cbf",
    "sac_dr_raw",
    "sac_dr_cbf",
]

Controller3DName = Literal[
    "pd3d_raw",
    "pd3d_cbf",
    "ppo3d_raw",
    "ppo3d_cbf",
    "sac3d_raw",
    "sac3d_cbf",
    "sac3d_dr_raw",
    "sac3d_dr_cbf",
]


class TwinSimulateIn(BaseModel):
    controller: ControllerName = "sac_cbf"
    seed: int = Field(default=1003, ge=0, le=100_000)
    health_index: float = Field(default=1.0, ge=0.2, le=1.0)
    obstacle_enabled: bool = True
    mass_scale: float = Field(default=1.0, ge=0.7, le=1.3)
    damping_scale: float = Field(default=1.0, ge=0.7, le=1.3)
    robust_cbf: bool = False


class Twin3DSimulateIn(BaseModel):
    controller: Controller3DName = "sac3d_cbf"
    seed: int = Field(default=3003, ge=0, le=100_000)
    health_index: float = Field(default=1.0, ge=0.2, le=1.0)
    obstacle_enabled: bool = True
    moving_obstacle: bool = True
    mass_scale: float = Field(default=1.0, ge=0.7, le=1.3)
    damping_scale: float = Field(default=1.0, ge=0.7, le=1.3)
    robust_cbf: bool = False
