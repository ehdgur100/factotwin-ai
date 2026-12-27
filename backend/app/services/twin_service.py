"""MuJoCo 디지털 트윈 실시간 에피소드 실행 서비스."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.config import MODELS_DIR, PPO_MODEL_NAME, SAC_MODEL_NAME
from physics.env import FactoryArmEnv, LINK1_LEN, LINK2_LEN, OBS_RADIUS, SAFE_RADIUS
from physics.safety_filter import CbfSafetyFilter, PdTaskSpaceController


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
    """MuJoCo FactoryArmEnv + PD/PPO/SAC + HOCBF 실시간 시뮬레이터."""

    def __init__(self, models_dir: Path | None = None) -> None:
        mdir = models_dir or MODELS_DIR
        self._lock = threading.Lock()
        self.env = FactoryArmEnv(obstacle_enabled=True, scenario_mode="crossing")
        self.pd_ctrl = PdTaskSpaceController()
        self.cbf_filter = CbfSafetyFilter(self.env.model)
        self.ppo_policy = _load_sb3_policy("PPO", mdir / PPO_MODEL_NAME)
        self.sac_policy = _load_sb3_policy("SAC", mdir / SAC_MODEL_NAME)

    def status(self) -> dict[str, Any]:
        return {
            "mujoco_ready": True,
            "ppo_loaded": self.ppo_policy is not None,
            "sac_loaded": self.sac_policy is not None,
        }

    def simulate(
        self,
        *,
        controller: str = "sac_cbf",
        seed: int = 1003,
        health_index: float = 1.0,
        obstacle_enabled: bool = True,
    ) -> dict[str, Any]:
        use_cbf = controller.endswith("_cbf")
        base_ctrl = controller.replace("_cbf", "").replace("_raw", "")

        fallback_used = False
        if base_ctrl == "sac" and self.sac_policy is None:
            base_ctrl = "pd_ik"
            fallback_used = True
        elif base_ctrl == "ppo" and self.ppo_policy is None:
            base_ctrl = "pd_ik"
            fallback_used = True

        with self._lock:
            obs, info = self.env.reset(
                seed=seed,
                options={"health_index": health_index, "obstacle_enabled": obstacle_enabled},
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
            min_clearance = float(info["min_clearance_m"])
            total_energy = 0.0
            interventions = 0
            ever_reached = False
            latencies_ms: list[float] = []

            for step_idx in range(1, self.env.max_steps + 1):
                t0 = time.perf_counter()
                if base_ctrl == "sac" and self.sac_policy is not None:
                    act, _ = self.sac_policy.predict(obs, deterministic=True)
                    tau_nom = np.asarray(act, dtype=np.float64) * self.env.tau_max
                elif base_ctrl == "ppo" and self.ppo_policy is not None:
                    act, _ = self.ppo_policy.predict(obs, deterministic=True)
                    tau_nom = np.asarray(act, dtype=np.float64) * self.env.tau_max
                else:
                    tau_nom = self.pd_ctrl.act_torque(self.env)

                cbf_intervened = False
                if use_cbf:
                    tau_cmd, sf_info = self.cbf_filter.filter_torque(self.env, tau_nom)
                    cbf_intervened = bool(sf_info["cbf_intervened"])
                    if cbf_intervened:
                        interventions += 1
                else:
                    tau_cmd = tau_nom
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                obs, _rew, _term, trunc, info = self.env.step_with_torque(tau_cmd)
                min_clearance = min(min_clearance, float(info["min_clearance_m"]))
                total_energy += float(info["step_energy_j"])
                if info["violated"]:
                    ever_violated = True
                    violation_steps += 1
                if info["reached"]:
                    ever_reached = True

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
                "fallback_to_pd": fallback_used,
                "seed": seed,
                "health_index": round(float(health_index), 3),
                "tau_max": [round(float(x), 2) for x in self.env.tau_max],
                "obstacle_enabled": obstacle_enabled,
                "link_lengths": [LINK1_LEN, LINK2_LEN],
                "obs_radius": OBS_RADIUS,
                "safe_radius": SAFE_RADIUS,
                "target_pos": [round(float(x), 4) for x in info["target_pos"]],
                "obstacle_pos": [round(float(x), 4) for x in info["obstacle_pos"]],
                "summary": {
                    "success": bool(final_dist < 0.06 or ever_reached),
                    "final_dist_m": round(final_dist, 4),
                    "ever_violated": ever_violated,
                    "violation_steps": violation_steps,
                    "min_clearance_m": round(min_clearance, 4),
                    "energy_j": round(total_energy, 3),
                    "steps": len(latencies_ms),
                    "cbf_intervention_rate": round(interventions / max(1, len(latencies_ms)), 4),
                    "control_latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
                    "control_latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
                },
                "frames": frames,
            }
