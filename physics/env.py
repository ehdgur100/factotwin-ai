"""MuJoCo 2자유도 제조 로봇팔 Gymnasium 환경.

설비 예지보전(PdM)의 RUL 예측 결과를 `health_index` (0.0~1.0)로 받아
액추에이터 최대 토크 저하와 관절 마찰(댐핑) 증가로 물리 모델에 직접 반영합니다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

MJCF_PATH = Path(__file__).resolve().parent / "mjcf" / "factory_arm.xml"

LINK1_LEN = 0.45
LINK2_LEN = 0.40
BASE_GEAR = np.array([28.0, 20.0], dtype=np.float64)
BASE_DAMPING = np.array([0.8, 0.6], dtype=np.float64)
OBS_RADIUS = 0.10
SAFETY_MARGIN = 0.04
SAFE_RADIUS = OBS_RADIUS + SAFETY_MARGIN  # 0.14m
REACH_TOL = 0.055
QD_MAX_2D = 3.8


def forward_kinematics_xy(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2링크 평면 기구학 (대시보드/보조 검증용)."""
    q1, q2 = float(q[0]), float(q[1])
    elbow = np.array([LINK1_LEN * np.cos(q1), LINK1_LEN * np.sin(q1)], dtype=np.float64)
    ee = elbow + np.array(
        [LINK2_LEN * np.cos(q1 + q2), LINK2_LEN * np.sin(q1 + q2)], dtype=np.float64
    )
    return elbow, ee


class FactoryArmEnv(gym.Env):
    """장애물 회피와 설비 열화(health_index)를 포함한 MuJoCo 로봇팔 도달 제어 환경."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        max_steps: int = 180,
        frame_skip: int = 5,
        obstacle_enabled: bool = True,
        randomize_health: bool = False,
        default_health: float = 1.0,
        scenario_mode: str = "crossing",
    ) -> None:
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
        self.data = mujoco.MjData(self.model)

        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.dt = float(self.model.opt.timestep) * frame_skip  # 0.01s (100Hz)
        self.obstacle_enabled = obstacle_enabled
        self.randomize_health = randomize_health
        self.default_health = float(np.clip(default_health, 0.1, 1.0))
        self.scenario_mode = scenario_mode

        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.elbow_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "elbow_site")
        self.link1_mid_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "link1_mid_site")
        self.link2_mid_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "link2_mid_site")
        self.link2_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "link2")
        self.arm_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("link1_geom", "elbow_cap", "link2_geom")
        ]
        self.obs_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_geom")
        self.q_lim_lo = self.model.jnt_range[:2, 0].copy()
        self.q_lim_hi = self.model.jnt_range[:2, 1].copy()
        self.target_mocap_id = int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_body")])
        self.obs_mocap_id = int(self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "obstacle_body")])
        self._base_body_mass = self.model.body_mass.copy()
        self._base_body_inertia = self.model.body_inertia.copy()

        # 관측 공간 (13차원): sin/cos(q1, q2), qd1, qd2, ee_xy, target_dxy, obs_dxy, health_index
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(13,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        self.health_index = self.default_health
        self.tau_max = BASE_GEAR.copy()
        self.mass_scale = 1.0
        self.damping_scale = 1.0
        self.torque_scale = 1.0
        self.payload_mass_kg = 0.0
        self.target_xy = np.array([0.55, 0.45], dtype=np.float64)
        self.obs_xy = np.array([0.68, 0.02], dtype=np.float64)
        self.step_count = 0
        self.prev_dist = 0.0

    def _apply_health_physics(self, health: float) -> None:
        h = float(np.clip(health, 0.1, 1.0))
        self.health_index = h
        # RUL이 낮을수록 토크 상한 감소(최소 45%까지), 관절 마찰 댐핑 증가(최대 2.0배)
        scale = 0.45 + 0.55 * h
        self.tau_max = BASE_GEAR * scale
        self.model.actuator_gear[:, 0] = self.tau_max
        self.model.dof_damping[:] = BASE_DAMPING * (1.0 + (1.0 - h) * 1.0)

    def _apply_dynamics_perturbation(
        self,
        *,
        mass_scale: float = 1.0,
        damping_scale: float = 1.0,
        torque_scale: float = 1.0,
        payload_mass_kg: float = 0.0,
    ) -> None:
        """Sim-to-Real 질량·관성·마찰·토크·페이로드 섭동을 실제 MuJoCo 플랜트에 반영합니다."""
        self.mass_scale = float(mass_scale)
        self.damping_scale = float(damping_scale)
        self.torque_scale = float(torque_scale)
        self.payload_mass_kg = float(payload_mass_kg)

        self.model.body_mass[:] = self._base_body_mass * self.mass_scale
        self.model.body_mass[self.link2_body_id] += self.payload_mass_kg
        self.model.body_inertia[:] = self._base_body_inertia * self.mass_scale
        self.model.dof_damping[:] = self.model.dof_damping[:] * self.damping_scale
        self.tau_max = self.tau_max * self.torque_scale
        self.model.actuator_gear[:, 0] = self.tau_max
        mujoco.mj_setConst(self.model, self.data)

    def _get_obs(self) -> np.ndarray:
        q = self.data.qpos[:2]
        qd = self.data.qvel[:2]
        ee = self.data.site_xpos[self.ee_site_id][:2]
        td = self.target_xy - ee
        od = (self.obs_xy - ee) if self.obstacle_enabled else np.array([2.0, 2.0], dtype=np.float64)
        return np.array(
            [
                np.sin(q[0]),
                np.cos(q[0]),
                np.sin(q[1]),
                np.cos(q[1]),
                qd[0],
                qd[1],
                ee[0],
                ee[1],
                td[0],
                td[1],
                od[0],
                od[1],
                self.health_index,
            ],
            dtype=np.float32,
        )

    def get_geom_clearance_m(self) -> float:
        """전 링크·엘보 캡 형상(geom)과 장애물 원통 사이의 최소 부호 있는 표면 거리(m)."""
        if not self.obstacle_enabled:
            return 1.0
        return min(
            float(mujoco.mj_geomDistance(self.model, self.data, gid, self.obs_geom_id, 2.0, None))
            for gid in self.arm_geom_ids
        )

    def get_clearance_m(self) -> float:
        """전 링크 형상 기준 장애물 표면까지의 최소 거리(m, 음수면 물리적 겹침)."""
        return self.get_geom_clearance_m()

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
            health = float(self.np_random.uniform(0.35, 1.0)) if self.randomize_health else self.default_health
        self._apply_health_physics(float(health))
        self._apply_dynamics_perturbation(
            mass_scale=float(opts.get("mass_scale", 1.0)),
            damping_scale=float(opts.get("damping_scale", 1.0)),
            torque_scale=float(opts.get("torque_scale", 1.0)),
            payload_mass_kg=float(opts.get("payload_mass_kg", 0.0)),
        )

        if "obstacle_enabled" in opts:
            self.obstacle_enabled = bool(opts["obstacle_enabled"])

        # 팔꿈치(r=0.45m)가 항상 통과할 수 있도록 장애물을 외곽(r=0.65~0.71m)에 배치합니다.
        if "q_init" in opts and "target_xy" in opts:
            q_init = np.asarray(opts["q_init"], dtype=np.float64)
            self.target_xy = np.asarray(opts["target_xy"], dtype=np.float64)
            self.obs_xy = np.asarray(opts.get("obs_xy", [0.68, 0.02]), dtype=np.float64)
        elif self.scenario_mode == "crossing":
            q1 = float(self.np_random.uniform(-0.75, -0.45))
            q2 = float(self.np_random.uniform(-0.15, 0.15))
            q_init = np.array([q1, q2], dtype=np.float64)
            _, ee_start = forward_kinematics_xy(q_init)
            start_angle = float(np.arctan2(ee_start[1], ee_start[0]))

            t_angle = float(self.np_random.uniform(0.45, 0.85))
            t_radius = float(self.np_random.uniform(0.64, 0.78))
            self.target_xy = np.array([t_radius * np.cos(t_angle), t_radius * np.sin(t_angle)], dtype=np.float64)

            obs_angle = 0.5 * (start_angle + t_angle) + float(self.np_random.uniform(-0.08, 0.08))
            obs_r = float(self.np_random.uniform(0.65, 0.71))
            self.obs_xy = np.array([obs_r * np.cos(obs_angle), obs_r * np.sin(obs_angle)], dtype=np.float64)
        else:
            q_init = np.array(
                [self.np_random.uniform(-1.0, 0.8), self.np_random.uniform(-0.8, 0.8)],
                dtype=np.float64,
            )
            t_angle = float(self.np_random.uniform(-0.9, 1.1))
            t_radius = float(self.np_random.uniform(0.48, 0.76))
            self.target_xy = np.array([t_radius * np.cos(t_angle), t_radius * np.sin(t_angle)], dtype=np.float64)
            self.obs_xy = np.array([0.66, 0.05], dtype=np.float64)

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:2] = q_init
        self.data.qvel[:2] = 0.0
        self.data.mocap_pos[self.target_mocap_id] = [self.target_xy[0], self.target_xy[1], 0.25]
        if self.obstacle_enabled:
            self.data.mocap_pos[self.obs_mocap_id] = [self.obs_xy[0], self.obs_xy[1], 0.25]
        else:
            self.data.mocap_pos[self.obs_mocap_id] = [3.0, 3.0, 0.25]
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        ee = self.data.site_xpos[self.ee_site_id][:2]
        self.prev_dist = float(np.linalg.norm(self.target_xy - ee))
        return self._get_obs(), self._build_info(np.zeros(2), 0.0, False)

    def _build_info(
        self,
        tau_applied: np.ndarray,
        energy_j: float,
        violated: bool,
        *,
        min_clearance_m: float | None = None,
        obs_violated: bool = False,
        joint_pos_violated: bool = False,
        joint_vel_violated: bool = False,
    ) -> dict[str, Any]:
        ee = self.data.site_xpos[self.ee_site_id][:2].copy()
        elbow = self.data.site_xpos[self.elbow_site_id][:2].copy()
        dist = float(np.linalg.norm(self.target_xy - ee))
        clearance = self.get_geom_clearance_m() if min_clearance_m is None else float(min_clearance_m)
        return {
            "q": self.data.qpos[:2].copy(),
            "qd": self.data.qvel[:2].copy(),
            "ee_pos": ee,
            "elbow_pos": elbow,
            "target_pos": self.target_xy.copy(),
            "obstacle_pos": self.obs_xy.copy(),
            "dist_to_target": dist,
            "min_clearance_m": clearance,
            "geom_clearance_m": clearance,
            "obs_violated": obs_violated,
            "joint_pos_violated": joint_pos_violated,
            "joint_vel_violated": joint_vel_violated,
            "violated": violated,
            "reached": dist < REACH_TOL,
            "step_energy_j": energy_j,
            "tau_applied": tau_applied.copy(),
            "tau_max": self.tau_max.copy(),
            "health_index": self.health_index,
        }

    def step_with_torque(self, torque: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """정규화 전 실제 관절 토크(Nm)를 직접 인가해 한 제어 스텝(10ms)을 진행합니다."""
        tau_cmd = np.clip(np.asarray(torque, dtype=np.float64), -self.tau_max, self.tau_max)
        norm_action = np.clip(tau_cmd / np.maximum(self.tau_max, 1e-6), -1.0, 1.0)
        return self.step(norm_action)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:2] = act
        step_energy = 0.0
        min_sub_clr = float("inf")
        obs_violated = False
        joint_pos_violated = False
        joint_vel_violated = False
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            tau_inst = act * self.tau_max
            step_energy += float(np.sum(np.abs(tau_inst * self.data.qvel[:2]))) * float(self.model.opt.timestep)
            sub_clr = self.get_geom_clearance_m()
            min_sub_clr = min(min_sub_clr, sub_clr)
            if self.obstacle_enabled and sub_clr < 0.0:
                obs_violated = True
            q_sub = self.data.qpos[:2]
            qd_sub = self.data.qvel[:2]
            if bool(np.any(q_sub < self.q_lim_lo - 1e-4) or np.any(q_sub > self.q_lim_hi + 1e-4)):
                joint_pos_violated = True
            if bool(np.any(np.abs(qd_sub) > QD_MAX_2D)):
                joint_vel_violated = True

        self.step_count += 1
        ee = self.data.site_xpos[self.ee_site_id][:2]
        dist = float(np.linalg.norm(self.target_xy - ee))
        progress = self.prev_dist - dist
        self.prev_dist = dist

        clearance = min_sub_clr if np.isfinite(min_sub_clr) else self.get_geom_clearance_m()
        violated = bool(obs_violated or joint_pos_violated or joint_vel_violated)
        reached = bool(dist < REACH_TOL)

        # 보상: 목표 접근 진척 + 근접 정밀 유도 - 정착 속도 감쇠 - 에너지 - 안전 구역 침범 벌점
        reward = (
            4.5 * progress
            + 0.7 * float(np.exp(-((dist / 0.12) ** 2)))
            - 0.15 * dist
            - 0.012 * float(np.sum(act ** 2))
        )
        if dist < 0.12:
            reward -= 0.04 * float(np.linalg.norm(self.data.qvel[:2]))
        max_abs_qvel = float(np.max(np.abs(self.data.qvel[:2])))
        if max_abs_qvel > 3.4:
            reward -= 0.12 * (max_abs_qvel - 3.4)
        if obs_violated:
            reward -= 1.5 + 6.0 * abs(min(0.0, clearance))
        elif self.obstacle_enabled and clearance < 0.04:
            reward -= 0.12 * (0.04 - clearance)

        if reached:
            reward += 1.5

        terminated = False
        truncated = self.step_count >= self.max_steps
        info = self._build_info(
            act * self.tau_max,
            step_energy,
            violated,
            min_clearance_m=clearance,
            obs_violated=obs_violated,
            joint_pos_violated=joint_pos_violated,
            joint_vel_violated=joint_vel_violated,
        )
        return self._get_obs(), float(reward), terminated, truncated, info
