"""MuJoCo 3자유도 공간 로봇팔 + 이동 장애물 Gymnasium 환경.

기존 2D 평면 환경과 달리 Z축 높이와 시간 가변(moving) 3D 구형 장애물을 포함하며,
장애물의 해석적 위치·속도·가속도(pos, vel, acc)를 시간 가변 HOCBF 안전 필터에 제공합니다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

MJCF_3D_PATH = Path(__file__).resolve().parent / "mjcf" / "factory_arm_3d.xml"

LINK1_3D_LEN = 0.42
LINK2_3D_LEN = 0.38
BASE_3D_Z = 0.30
BASE_GEAR_3D = np.array([32.0, 34.0, 24.0], dtype=np.float64)
BASE_DAMPING_3D = np.array([0.9, 1.0, 0.7], dtype=np.float64)
OBS_RADIUS_3D = 0.11
SAFETY_MARGIN_3D = 0.04
SAFE_RADIUS_3D = OBS_RADIUS_3D + SAFETY_MARGIN_3D  # 0.15m
FLOOR_Z_MIN = 0.08
REACH_TOL_3D = 0.065


class FactoryArm3DEnv(gym.Env):
    """3-DOF 공간 도달 제어 및 이동 장애물 회피 환경 (설비 열화·동역학 섭동 연동)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        max_steps: int = 200,
        frame_skip: int = 5,
        obstacle_enabled: bool = True,
        moving_obstacle: bool = True,
        randomize_health: bool = False,
        default_health: float = 1.0,
    ) -> None:
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(MJCF_3D_PATH))
        self.data = mujoco.MjData(self.model)

        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.dt = float(self.model.opt.timestep) * frame_skip  # 0.01s (100Hz)
        self.obstacle_enabled = obstacle_enabled
        self.moving_obstacle = moving_obstacle
        self.randomize_health = randomize_health
        self.default_health = float(np.clip(default_health, 0.2, 1.0))

        self.shoulder_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "shoulder_site")
        self.elbow_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "elbow_site")
        self.link2_mid_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "link2_mid_site")
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.target_mocap_id = int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_body")])
        self.obs_mocap_id = int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obstacle_body")])
        self._base_body_mass = self.model.body_mass.copy()
        self._base_body_inertia = self.model.body_inertia.copy()

        # 관측 22차원: sin/cos(q)(6) + qd(3) + ee(3) + target_d(3) + obs_d(3) + obs_v(3) + health(1)
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(22,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        self.health_index = self.default_health
        self.tau_max = BASE_GEAR_3D.copy()
        self.target_xyz = np.array([0.48, 0.38, 0.48], dtype=np.float64)
        self.obs_center = np.array([0.62, 0.0, 0.40], dtype=np.float64)
        self.obs_amp = np.array([0.04, 0.14, 0.10], dtype=np.float64)
        self.obs_omega = np.array([1.6, 2.0, 1.5], dtype=np.float64)
        self.obs_phase = np.zeros(3, dtype=np.float64)
        self.obs_pos = self.obs_center.copy()
        self.obs_vel = np.zeros(3, dtype=np.float64)
        self.obs_acc = np.zeros(3, dtype=np.float64)
        self.step_count = 0
        self.prev_dist = 0.0

    def _apply_health_physics(self, health: float) -> None:
        h = float(np.clip(health, 0.2, 1.0))
        self.health_index = h
        scale = 0.45 + 0.55 * h
        self.tau_max = BASE_GEAR_3D * scale
        self.model.actuator_gear[:, 0] = self.tau_max
        self.model.dof_damping[:] = BASE_DAMPING_3D * (1.0 + (1.0 - h) * 1.0)

    def _apply_dynamics_perturbation(self, mass_scale: float = 1.0, damping_scale: float = 1.0) -> None:
        self.model.body_mass[:] = self._base_body_mass * float(mass_scale)
        self.model.body_inertia[:] = self._base_body_inertia * float(mass_scale)
        self.model.dof_damping[:] = self.model.dof_damping[:] * float(damping_scale)
        mujoco.mj_setConst(self.model, self.data)

    def get_obstacle_kinematics(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """시각 t(초)에서 이동 장애물의 해석적 (위치, 속도, 가속도)를 반환합니다."""
        if not self.moving_obstacle:
            return self.obs_center.copy(), np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        arg = self.obs_omega * t + self.obs_phase
        pos = self.obs_center + self.obs_amp * np.sin(arg)
        vel = self.obs_amp * self.obs_omega * np.cos(arg)
        acc = -self.obs_amp * (self.obs_omega ** 2) * np.sin(arg)
        return pos, vel, acc

    def _sync_obstacle(self, t: float) -> None:
        self.obs_pos, self.obs_vel, self.obs_acc = self.get_obstacle_kinematics(t)
        if self.obstacle_enabled:
            self.data.mocap_pos[self.obs_mocap_id] = self.obs_pos
        else:
            self.data.mocap_pos[self.obs_mocap_id] = [3.0, 3.0, 2.0]

    def _get_obs(self) -> np.ndarray:
        q = self.data.qpos[:3]
        qd = self.data.qvel[:3]
        ee = self.data.site_xpos[self.ee_site_id]
        td = self.target_xyz - ee
        od = (self.obs_pos - ee) if self.obstacle_enabled else np.array([2.0, 2.0, 2.0], dtype=np.float64)
        ov = self.obs_vel if self.obstacle_enabled else np.zeros(3, dtype=np.float64)
        return np.concatenate(
            [
                np.sin(q),
                np.cos(q),
                qd,
                ee,
                td,
                od,
                ov,
                np.array([self.health_index], dtype=np.float64),
            ]
        ).astype(np.float32)

    def get_clearance_m(self) -> float:
        """엔드이펙터·팔꿈치·링크2 중점 기준 이동 장애물 및 바닥 최소 여유 거리(m)."""
        floor_clr = min(
            float(self.data.site_xpos[sid][2] - FLOOR_Z_MIN)
            for sid in (self.ee_site_id, self.elbow_site_id, self.link2_mid_id)
        )
        if not self.obstacle_enabled:
            return floor_clr
        obs_clr = min(
            float(np.linalg.norm(self.data.site_xpos[sid] - self.obs_pos)) - SAFE_RADIUS_3D
            for sid in (self.ee_site_id, self.elbow_site_id, self.link2_mid_id)
        )
        return min(obs_clr, floor_clr)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}

        health = opts.get("health_index")
        if health is None:
            health = float(self.np_random.uniform(0.4, 1.0)) if self.randomize_health else self.default_health
        self._apply_health_physics(float(health))
        self._apply_dynamics_perturbation(
            mass_scale=float(opts.get("mass_scale", 1.0)),
            damping_scale=float(opts.get("damping_scale", 1.0)),
        )

        if "obstacle_enabled" in opts:
            self.obstacle_enabled = bool(opts["obstacle_enabled"])
        if "moving_obstacle" in opts:
            self.moving_obstacle = bool(opts["moving_obstacle"])

        # 시작 자세(우측 하단), 목표 자세(좌측 상단) 사이를 이동 장애물이 가로지르도록 배치
        q_init = np.array(
            [
                float(self.np_random.uniform(-0.72, -0.45)),
                float(self.np_random.uniform(-0.28, -0.10)),
                float(self.np_random.uniform(0.15, 0.40)),
            ],
            dtype=np.float64,
        )
        t_yaw = float(self.np_random.uniform(0.48, 0.82))
        t_rad = float(self.np_random.uniform(0.54, 0.66))
        t_z = float(self.np_random.uniform(0.44, 0.62))
        self.target_xyz = np.array([t_rad * np.cos(t_yaw), t_rad * np.sin(t_yaw), t_z], dtype=np.float64)

        obs_yaw = float(self.np_random.uniform(-0.08, 0.14))
        obs_rad = float(self.np_random.uniform(0.60, 0.66))
        obs_z = float(self.np_random.uniform(0.36, 0.46))
        self.obs_center = np.array([obs_rad * np.cos(obs_yaw), obs_rad * np.sin(obs_yaw), obs_z], dtype=np.float64)
        self.obs_phase = self.np_random.uniform(0.0, 2.0 * np.pi, size=3)

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = q_init
        self.data.qvel[:3] = 0.0
        self.data.mocap_pos[self.target_mocap_id] = self.target_xyz
        self._sync_obstacle(0.0)
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        ee = self.data.site_xpos[self.ee_site_id]
        self.prev_dist = float(np.linalg.norm(self.target_xyz - ee))
        return self._get_obs(), self._build_info(np.zeros(3), 0.0, False)

    def _build_info(self, tau_applied: np.ndarray, energy_j: float, violated: bool) -> dict[str, Any]:
        ee = self.data.site_xpos[self.ee_site_id].copy()
        dist = float(np.linalg.norm(self.target_xyz - ee))
        clr = self.get_clearance_m()
        return {
            "q": self.data.qpos[:3].copy(),
            "qd": self.data.qvel[:3].copy(),
            "shoulder_pos": self.data.site_xpos[self.shoulder_site_id].copy(),
            "elbow_pos": self.data.site_xpos[self.elbow_site_id].copy(),
            "ee_pos": ee,
            "target_pos": self.target_xyz.copy(),
            "obstacle_pos": self.obs_pos.copy(),
            "obstacle_vel": self.obs_vel.copy(),
            "dist_to_target": dist,
            "min_clearance_m": clr,
            "violated": violated,
            "reached": dist < REACH_TOL_3D,
            "step_energy_j": energy_j,
            "tau_applied": tau_applied.copy(),
            "tau_max": self.tau_max.copy(),
            "health_index": self.health_index,
        }

    def step_with_torque(self, torque: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        tau_cmd = np.clip(np.asarray(torque, dtype=np.float64), -self.tau_max, self.tau_max)
        norm_act = np.clip(tau_cmd / np.maximum(self.tau_max, 1e-6), -1.0, 1.0)
        return self.step(norm_act)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:3] = act
        step_energy = 0.0
        t_base = self.step_count * self.dt
        for sub_i in range(self.frame_skip):
            t_cur = t_base + sub_i * float(self.model.opt.timestep)
            self._sync_obstacle(t_cur)
            mujoco.mj_step(self.model, self.data)
            tau_inst = act * self.tau_max
            step_energy += float(np.sum(np.abs(tau_inst * self.data.qvel[:3]))) * float(self.model.opt.timestep)

        self.step_count += 1
        self._sync_obstacle(self.step_count * self.dt)
        ee = self.data.site_xpos[self.ee_site_id]
        dist = float(np.linalg.norm(self.target_xyz - ee))
        progress = self.prev_dist - dist
        self.prev_dist = dist

        clr = self.get_clearance_m()
        violated = bool(clr < 0.0)
        reached = bool(dist < REACH_TOL_3D)

        reward = (
            4.5 * progress
            + 0.75 * float(np.exp(-((dist / 0.14) ** 2)))
            - 0.15 * dist
            - 0.010 * float(np.sum(act ** 2))
        )
        if dist < 0.14:
            reward -= 0.03 * float(np.linalg.norm(self.data.qvel[:3]))
        max_qd = float(np.max(np.abs(self.data.qvel[:3])))
        if max_qd > 3.6:
            reward -= 0.10 * (max_qd - 3.6)
        if violated:
            reward -= 1.5 + 6.0 * abs(clr)
        elif clr < 0.04:
            reward -= 0.12 * (0.04 - clr)
        if reached:
            reward += 1.5

        truncated = self.step_count >= self.max_steps
        info = self._build_info(act * self.tau_max, step_energy, violated)
        return self._get_obs(), float(reward), False, truncated, info
