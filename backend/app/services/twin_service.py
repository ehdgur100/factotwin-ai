"""MuJoCo 2D(2-DOF) 및 3D(3-DOF 이동 장애물) 디지털 트윈 실시간 시뮬레이션 서비스."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.config import (
    MODELS_DIR,
    PPO_3D_MODEL_NAME,
    PPO_INLOOP_MODEL_NAME,
    PPO_MODEL_NAME,
    SAC_3D_DR_MODEL_NAME,
    SAC_3D_MODEL_NAME,
    SAC_DR_MODEL_NAME,
    SAC_MODEL_NAME,
)
from physics.env import FactoryArmEnv, LINK1_LEN, LINK2_LEN, OBS_RADIUS, SAFE_RADIUS
from physics.env_3d import (
    FLOOR_Z_MIN,
    FactoryArm3DEnv,
    LINK1_3D_LEN,
    LINK2_3D_LEN,
    OBS_RADIUS_3D,
    SAFE_RADIUS_3D,
)
from physics.safety_filter import CbfSafetyFilter, PdTaskSpaceController
from physics.safety_filter_3d import CbfSafetyFilter3D, Pd3DController


def _load_sb3_policy(cls_name: str, path: Path):
    if not path.is_file():
        return None
    try:
        from stable_baselines3 import PPO, SAC

        cls = PPO if cls_name == "PPO" else SAC
        return cls.load(str(path), device="cpu")
    except Exception:
        return None


class TwinService:
    """MuJoCo 2D/3D 로봇팔 + PD/PPO/SAC + 표준/강건/시간가변 HOCBF 시뮬레이터."""

    def __init__(self, models_dir: Path | None = None) -> None:
        mdir = models_dir or MODELS_DIR
        self._lock = threading.Lock()

        # 2D (2-DOF)
        self.env = FactoryArmEnv(obstacle_enabled=True, scenario_mode="crossing")
        self.pd_ctrl = PdTaskSpaceController()
        self.cbf_filter = CbfSafetyFilter(self.env.model, use_nominal_model=True)
        self.cbf_filter_robust = CbfSafetyFilter(
            self.env.model,
            use_nominal_model=True,
            robust_disturbance_bound=0.5,
            extra_margin_m=0.005,
        )
        self.ppo_policy = _load_sb3_policy("PPO", mdir / PPO_MODEL_NAME)
        self.ppo_inloop_policy = _load_sb3_policy("PPO", mdir / PPO_INLOOP_MODEL_NAME)
        self.sac_policy = _load_sb3_policy("SAC", mdir / SAC_MODEL_NAME)
        self.sac_dr_policy = _load_sb3_policy("SAC", mdir / SAC_DR_MODEL_NAME)

        # 3D (3-DOF 이동 장애물)
        self.env3d = FactoryArm3DEnv(obstacle_enabled=True, moving_obstacle=True)
        self.pd3d_ctrl = Pd3DController()
        self.cbf3d_filter = CbfSafetyFilter3D(self.env3d.model, use_nominal_model=True)
        self.cbf3d_filter_robust = CbfSafetyFilter3D(
            self.env3d.model,
            use_nominal_model=True,
            robust_disturbance_bound=1.0,
            extra_margin_m=0.016,
        )
        self.ppo3d_policy = _load_sb3_policy("PPO", mdir / PPO_3D_MODEL_NAME)
        self.sac3d_policy = _load_sb3_policy("SAC", mdir / SAC_3D_MODEL_NAME)
        self.sac3d_dr_policy = _load_sb3_policy("SAC", mdir / SAC_3D_DR_MODEL_NAME)

    def status(self) -> dict[str, Any]:
        return {
            "mujoco_ready": True,
            "ppo_loaded": self.ppo_policy is not None,
            "ppo_inloop_loaded": self.ppo_inloop_policy is not None,
            "sac_loaded": self.sac_policy is not None,
            "sac_dr_loaded": self.sac_dr_policy is not None,
            "ppo3d_loaded": self.ppo3d_policy is not None,
            "sac3d_loaded": self.sac3d_policy is not None,
            "sac3d_dr_loaded": self.sac3d_dr_policy is not None,
        }

    def simulate(
        self,
        *,
        controller: str = "sac_cbf",
        seed: int = 1003,
        health_index: float = 1.0,
        obstacle_enabled: bool = True,
        mass_scale: float = 1.0,
        damping_scale: float = 1.0,
        robust_cbf: bool = False,
    ) -> dict[str, Any]:
        use_cbf = controller.endswith("_cbf")
        suffix = "_cbf" if use_cbf else "_raw"
        base_ctrl = controller.replace("_cbf", "").replace("_raw", "")

        fallback_used = False
        fallback_to_pd = False
        fallback_reason: str | None = None
        if base_ctrl == "sac_dr" and self.sac_dr_policy is None:
            fallback_used = True
            if self.sac_policy is not None:
                base_ctrl = "sac"
                fallback_reason = "sac_dr_factory_arm.zip 없음으로 일반 SAC 정책으로 대체 실행"
            else:
                base_ctrl = "pd_ik"
                fallback_to_pd = True
                fallback_reason = "sac_dr_factory_arm.zip 및 sac_factory_arm.zip 없음으로 PD 제어기로 대체 실행"
        elif base_ctrl == "sac" and self.sac_policy is None:
            base_ctrl = "pd_ik"
            fallback_used = True
            fallback_to_pd = True
            fallback_reason = "sac_factory_arm.zip 없음으로 PD 제어기로 대체 실행"
        elif base_ctrl == "ppo_inloop" and self.ppo_inloop_policy is None:
            base_ctrl = "pd_ik"
            fallback_used = True
            fallback_to_pd = True
            fallback_reason = "ppo_inloop_cbf_factory_arm.zip 없음으로 PD 제어기로 대체 실행"
        elif base_ctrl == "ppo" and self.ppo_policy is None:
            base_ctrl = "pd_ik"
            fallback_used = True
            fallback_to_pd = True
            fallback_reason = "ppo_factory_arm.zip 없음으로 PD 제어기로 대체 실행"

        executed_controller = f"{base_ctrl}{suffix}"
        active_cbf = (self.cbf_filter_robust if robust_cbf else self.cbf_filter) if use_cbf else None

        with self._lock:
            obs, info = self.env.reset(
                seed=seed,
                options={
                    "health_index": health_index,
                    "obstacle_enabled": obstacle_enabled,
                    "mass_scale": mass_scale,
                    "damping_scale": damping_scale,
                },
            )
            frames: list[dict[str, Any]] = [
                {
                    "step": 0,
                    "q": [round(float(x), 4) for x in info["q"]],
                    "elbow": [round(float(x), 4) for x in info["elbow_pos"]],
                    "ee": [round(float(x), 4) for x in info["ee_pos"]],
                    "clearance_m": round(float(info["min_clearance_m"]), 4),
                    "tau": [0.0, 0.0],
                    "violated": bool(info["violated"]),
                    "cbf_intervened": False,
                }
            ]

            ever_violated = False
            violation_steps = 0
            obs_violation_steps = 0
            joint_pos_violation_steps = 0
            joint_vel_violation_steps = 0
            min_clearance = float(info["min_clearance_m"])
            total_energy = 0.0
            interventions = 0
            ever_reached = False
            settled_tail = 0
            latencies_ms: list[float] = []

            for step_idx in range(1, self.env.max_steps + 1):
                t0 = time.perf_counter()
                if base_ctrl == "sac_dr" and self.sac_dr_policy is not None:
                    act, _ = self.sac_dr_policy.predict(obs, deterministic=True)
                    tau_nom = np.asarray(act, dtype=np.float64) * self.env.tau_max
                elif base_ctrl == "sac" and self.sac_policy is not None:
                    act, _ = self.sac_policy.predict(obs, deterministic=True)
                    tau_nom = np.asarray(act, dtype=np.float64) * self.env.tau_max
                elif base_ctrl == "ppo_inloop" and self.ppo_inloop_policy is not None:
                    act, _ = self.ppo_inloop_policy.predict(obs, deterministic=True)
                    tau_nom = np.asarray(act, dtype=np.float64) * self.env.tau_max
                elif base_ctrl == "ppo" and self.ppo_policy is not None:
                    act, _ = self.ppo_policy.predict(obs, deterministic=True)
                    tau_nom = np.asarray(act, dtype=np.float64) * self.env.tau_max
                else:
                    tau_nom = self.pd_ctrl.act_torque(self.env)

                cbf_intervened = False
                if active_cbf is not None:
                    tau_cmd, sf_info = active_cbf.filter_torque(self.env, tau_nom)
                    cbf_intervened = bool(sf_info["cbf_intervened"])
                    if cbf_intervened:
                        interventions += 1
                else:
                    tau_cmd = tau_nom
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                obs, _rew, _term, trunc, info = self.env.step_with_torque(tau_cmd)
                min_clearance = min(min_clearance, float(info["min_clearance_m"]))
                total_energy += float(info["step_energy_j"])
                if info.get("obs_violated"):
                    obs_violation_steps += 1
                if info.get("joint_pos_violated"):
                    joint_pos_violation_steps += 1
                if info.get("joint_vel_violated"):
                    joint_vel_violation_steps += 1
                if info["violated"]:
                    ever_violated = True
                    violation_steps += 1
                if info["reached"]:
                    ever_reached = True
                if info["dist_to_target"] < 0.06 and not info["violated"]:
                    settled_tail += 1
                else:
                    settled_tail = 0

                frames.append(
                    {
                        "step": step_idx,
                        "q": [round(float(x), 4) for x in info["q"]],
                        "elbow": [round(float(x), 4) for x in info["elbow_pos"]],
                        "ee": [round(float(x), 4) for x in info["ee_pos"]],
                        "clearance_m": round(float(info["min_clearance_m"]), 4),
                        "tau": [round(float(x), 3) for x in info["tau_applied"]],
                        "violated": bool(info["violated"]),
                        "cbf_intervened": cbf_intervened,
                    }
                )
                if trunc:
                    break

            lat_arr = np.asarray(latencies_ms, dtype=np.float64)
            final_dist = float(info["dist_to_target"])
            return {
                "controller": controller,
                "requested_controller": controller,
                "executed_controller": executed_controller,
                "fallback_used": fallback_used,
                "fallback_to_pd": fallback_to_pd,
                "fallback_reason": fallback_reason,
                "seed": seed,
                "health_index": round(float(health_index), 3),
                "mass_scale": round(float(mass_scale), 3),
                "damping_scale": round(float(damping_scale), 3),
                "robust_cbf": bool(robust_cbf),
                "tau_max": [round(float(x), 2) for x in self.env.tau_max],
                "obstacle_enabled": obstacle_enabled,
                "link_lengths": [LINK1_LEN, LINK2_LEN],
                "obs_radius": OBS_RADIUS,
                "safe_radius": SAFE_RADIUS,
                "target_pos": [round(float(x), 4) for x in info["target_pos"]],
                "obstacle_pos": [round(float(x), 4) for x in info["obstacle_pos"]],
                "summary": {
                    "success": bool(final_dist < 0.06 or ever_reached),
                    "settled_success": bool(settled_tail >= 10 and not ever_violated),
                    "settled_steps": settled_tail,
                    "final_dist_m": round(final_dist, 4),
                    "ever_violated": ever_violated,
                    "violation_steps": violation_steps,
                    "obs_violation_steps": obs_violation_steps,
                    "floor_violation_steps": 0,
                    "joint_pos_violation_steps": joint_pos_violation_steps,
                    "joint_vel_violation_steps": joint_vel_violation_steps,
                    "min_clearance_m": round(min_clearance, 4),
                    "energy_j": round(total_energy, 3),
                    "steps": len(latencies_ms),
                    "cbf_intervention_rate": round(interventions / max(1, len(latencies_ms)), 4),
                    "control_latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
                    "control_latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
                },
                "frames": frames,
            }

    def simulate_3d(
        self,
        *,
        controller: str = "sac3d_cbf",
        seed: int = 3003,
        health_index: float = 1.0,
        obstacle_enabled: bool = True,
        moving_obstacle: bool = True,
        mass_scale: float = 1.0,
        damping_scale: float = 1.0,
        robust_cbf: bool = False,
    ) -> dict[str, Any]:
        use_cbf = controller.endswith("_cbf")
        suffix = "_cbf" if use_cbf else "_raw"
        base_ctrl = controller.replace("_cbf", "").replace("_raw", "")

        fallback_used = False
        fallback_to_pd = False
        fallback_reason: str | None = None
        if base_ctrl == "sac3d_dr" and self.sac3d_dr_policy is None:
            fallback_used = True
            if self.sac3d_policy is not None:
                base_ctrl = "sac3d"
                fallback_reason = "sac_arm3d_dr.zip 없음으로 일반 3D SAC 정책으로 대체 실행"
            else:
                base_ctrl = "pd3d"
                fallback_to_pd = True
                fallback_reason = "sac_arm3d_dr.zip 및 sac_arm3d.zip 없음으로 3D PD 제어기로 대체 실행"
        elif base_ctrl == "sac3d" and self.sac3d_policy is None:
            base_ctrl = "pd3d"
            fallback_used = True
            fallback_to_pd = True
            fallback_reason = "sac_arm3d.zip 없음으로 3D PD 제어기로 대체 실행"
        elif base_ctrl == "ppo3d" and self.ppo3d_policy is None:
            base_ctrl = "pd3d"
            fallback_used = True
            fallback_to_pd = True
            fallback_reason = "ppo_arm3d.zip 없음으로 3D PD 제어기로 대체 실행"

        executed_controller = f"{base_ctrl}{suffix}"
        active_cbf = (self.cbf3d_filter_robust if robust_cbf else self.cbf3d_filter) if use_cbf else None

        with self._lock:
            obs, info = self.env3d.reset(
                seed=seed,
                options={
                    "health_index": health_index,
                    "obstacle_enabled": obstacle_enabled,
                    "moving_obstacle": moving_obstacle,
                    "mass_scale": mass_scale,
                    "damping_scale": damping_scale,
                },
            )
            frames: list[dict[str, Any]] = [
                {
                    "step": 0,
                    "q": [round(float(x), 4) for x in info["q"]],
                    "shoulder": [round(float(x), 4) for x in info["shoulder_pos"]],
                    "elbow": [round(float(x), 4) for x in info["elbow_pos"]],
                    "ee": [round(float(x), 4) for x in info["ee_pos"]],
                    "obstacle_pos": [round(float(x), 4) for x in info["obstacle_pos"]],
                    "clearance_m": round(float(info["min_clearance_m"]), 4),
                    "tau": [0.0, 0.0, 0.0],
                    "violated": bool(info["violated"]),
                    "cbf_intervened": False,
                }
            ]
            ever_violated = False
            violation_steps = 0
            obs_violation_steps = 0
            floor_violation_steps = 0
            joint_pos_violation_steps = 0
            joint_vel_violation_steps = 0
            min_clearance = float(info["min_clearance_m"])
            total_energy = 0.0
            interventions = 0
            ever_reached = False
            settled_tail = 0
            latencies_ms: list[float] = []

            for step_idx in range(1, self.env3d.max_steps + 1):
                t0 = time.perf_counter()
                if base_ctrl == "sac3d_dr" and self.sac3d_dr_policy is not None:
                    act, _ = self.sac3d_dr_policy.predict(obs, deterministic=True)
                    tau_nom = np.asarray(act, dtype=np.float64) * self.env3d.tau_max
                elif base_ctrl == "sac3d" and self.sac3d_policy is not None:
                    act, _ = self.sac3d_policy.predict(obs, deterministic=True)
                    tau_nom = np.asarray(act, dtype=np.float64) * self.env3d.tau_max
                elif base_ctrl == "ppo3d" and self.ppo3d_policy is not None:
                    act, _ = self.ppo3d_policy.predict(obs, deterministic=True)
                    tau_nom = np.asarray(act, dtype=np.float64) * self.env3d.tau_max
                else:
                    tau_nom = self.pd3d_ctrl.act_torque(self.env3d)

                cbf_intervened = False
                if active_cbf is not None:
                    tau_cmd, sf_info = active_cbf.filter_torque(self.env3d, tau_nom)
                    cbf_intervened = bool(sf_info["cbf_intervened"])
                    if cbf_intervened:
                        interventions += 1
                else:
                    tau_cmd = tau_nom
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                obs, _rew, _term, trunc, info = self.env3d.step_with_torque(tau_cmd)
                min_clearance = min(min_clearance, float(info["min_clearance_m"]))
                total_energy += float(info["step_energy_j"])
                if info.get("obs_violated"):
                    obs_violation_steps += 1
                if info.get("floor_violated"):
                    floor_violation_steps += 1
                if info.get("joint_pos_violated"):
                    joint_pos_violation_steps += 1
                if info.get("joint_vel_violated"):
                    joint_vel_violation_steps += 1
                if info["violated"]:
                    ever_violated = True
                    violation_steps += 1
                if info["reached"]:
                    ever_reached = True
                if info["dist_to_target"] < 0.075 and not info["violated"]:
                    settled_tail += 1
                else:
                    settled_tail = 0

                frames.append(
                    {
                        "step": step_idx,
                        "q": [round(float(x), 4) for x in info["q"]],
                        "shoulder": [round(float(x), 4) for x in info["shoulder_pos"]],
                        "elbow": [round(float(x), 4) for x in info["elbow_pos"]],
                        "ee": [round(float(x), 4) for x in info["ee_pos"]],
                        "obstacle_pos": [round(float(x), 4) for x in info["obstacle_pos"]],
                        "clearance_m": round(float(info["min_clearance_m"]), 4),
                        "tau": [round(float(x), 3) for x in info["tau_applied"]],
                        "violated": bool(info["violated"]),
                        "cbf_intervened": cbf_intervened,
                    }
                )
                if trunc:
                    break

            lat_arr = np.asarray(latencies_ms, dtype=np.float64)
            final_dist = float(info["dist_to_target"])
            return {
                "controller": controller,
                "requested_controller": controller,
                "executed_controller": executed_controller,
                "fallback_used": fallback_used,
                "fallback_to_pd": fallback_to_pd,
                "fallback_reason": fallback_reason,
                "seed": seed,
                "health_index": round(float(health_index), 3),
                "mass_scale": round(float(mass_scale), 3),
                "damping_scale": round(float(damping_scale), 3),
                "robust_cbf": bool(robust_cbf),
                "obstacle_enabled": obstacle_enabled,
                "moving_obstacle": moving_obstacle,
                "tau_max": [round(float(x), 2) for x in self.env3d.tau_max],
                "link_lengths": [LINK1_3D_LEN, LINK2_3D_LEN],
                "obs_radius": OBS_RADIUS_3D,
                "safe_radius": SAFE_RADIUS_3D,
                "floor_z_min": FLOOR_Z_MIN,
                "target_pos": [round(float(x), 4) for x in info["target_pos"]],
                "summary": {
                    "success": bool(final_dist < 0.075 or ever_reached),
                    "settled_success": bool(settled_tail >= 10 and not ever_violated),
                    "settled_steps": settled_tail,
                    "final_dist_m": round(final_dist, 4),
                    "ever_violated": ever_violated,
                    "violation_steps": violation_steps,
                    "obs_violation_steps": obs_violation_steps,
                    "floor_violation_steps": floor_violation_steps,
                    "joint_pos_violation_steps": joint_pos_violation_steps,
                    "joint_vel_violation_steps": joint_vel_violation_steps,
                    "min_clearance_m": round(min_clearance, 4),
                    "energy_j": round(total_energy, 3),
                    "steps": len(latencies_ms),
                    "cbf_intervention_rate": round(interventions / max(1, len(latencies_ms)), 4),
                    "control_latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
                    "control_latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
                },
                "frames": frames,
            }
