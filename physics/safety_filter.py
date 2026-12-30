"""실시간 2차 High-Order Control Barrier Function(HOCBF) QP 안전 필터 및 작업공간 PD 제어기.

MuJoCo의 현재 질량행렬(M), 코리올리·중력항(qfrc_bias), 수동 마찰항(qfrc_passive),
그리고 유한차분으로 계산한 자코비안 시간 미분(Jdot @ qd)을 사용해
안전 제약(장애물 회피, 관절 각도/속도 한계)을 토크에 대한 선형 부등식으로 변환하고
명목 제어 토크(tau_nom)와의 L2 거리를 최소화하는 QP를 푼다.
"""

from __future__ import annotations

import time
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import minimize

from physics.env import BASE_DAMPING, BASE_GEAR, FactoryArmEnv, MJCF_PATH, QD_MAX_2D, SAFE_RADIUS


class PdTaskSpaceController:
    """자코비안 전치 기반 작업공간 PD 제어기 (장애물 회피 없음, 기준선 용도)."""

    def __init__(self, kp: float = 110.0, kd: float = 14.0, joint_kd: float = 3.2) -> None:
        self.kp = kp
        self.kd = kd
        self.joint_kd = joint_kd

    def act_torque(self, env: FactoryArmEnv) -> np.ndarray:
        model, data = env.model, env.data
        mujoco.mj_forward(model, data)
        ee = data.site_xpos[env.ee_site_id][:2]
        err = env.target_xy - ee

        jacp = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jacSite(model, data, jacp, None, env.ee_site_id)
        J = jacp[:2, :2]
        qd = data.qvel[:2]
        v_ee = J @ qd

        f_task = self.kp * err - self.kd * v_ee
        tau = J.T @ f_task - self.joint_kd * qd + (data.qfrc_bias[:2] - data.qfrc_passive[:2])
        return np.clip(tau, -env.tau_max, env.tau_max)


class CbfSafetyFilter:
    """실시간 HOCBF-QP 토크 안전 필터 (전 링크 형상 거리 + 명목 모델 분리 + 강건 외란 여유)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        safe_radius: float = SAFE_RADIUS,
        surface_margin_m: float = 0.015,
        obs_k1: float = 4.5,
        obs_k2: float = 5.5,
        joint_k1: float = 5.0,
        joint_k2: float = 6.0,
        vel_k: float = 7.0,
        qd_max: float = QD_MAX_2D,
        slack_weight: float = 2e4,
        use_nominal_model: bool = True,
        robust_disturbance_bound: float = 0.0,
        extra_margin_m: float = 0.0,
        maxiter: int = 60,
    ) -> None:
        self.use_nominal_model = use_nominal_model
        self.robust_disturbance_bound = float(max(0.0, robust_disturbance_bound))
        self.extra_margin_m = float(max(0.0, extra_margin_m))
        self.surface_margin_m = float(max(0.0, surface_margin_m))
        self.maxiter = int(maxiter)

        if use_nominal_model:
            self._nom_model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
            self._nom_data = mujoco.MjData(self._nom_model)
            self.model = self._nom_model
        else:
            self._nom_model = None
            self._nom_data = None
            self.model = model
        self._scratch = mujoco.MjData(self.model)

        self.safe_radius = safe_radius
        self.obs_k1 = obs_k1
        self.obs_k2 = obs_k2
        self.joint_k1 = joint_k1
        self.joint_k2 = joint_k2
        self.vel_k = vel_k
        self.qd_max = qd_max
        self.slack_weight = slack_weight

        self.arm_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("link1_geom", "elbow_cap", "link2_geom")
        ]
        self.obs_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "obstacle_geom")
        self.site_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "link2_mid_site"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "elbow_site"),
        ]
        self.q_min = self.model.jnt_range[:2, 0].copy() + 0.05
        self.q_max = self.model.jnt_range[:2, 1].copy() - 0.05

    def _point_jac_and_jdot_qd(
        self,
        body_id: int,
        p_local: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        eps = 1e-5
        d = self._scratch
        d.qpos[:2] = q
        d.qvel[:2] = qd
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        pw = d.xpos[body_id] + d.xmat[body_id].reshape(3, 3) @ p_local
        jac = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jac(self.model, d, jac, None, pw, body_id)
        J = jac[:2, :2].copy()

        d.qpos[:2] = q + eps * qd
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        pwp = d.xpos[body_id] + d.xmat[body_id].reshape(3, 3) @ p_local
        jp = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jac(self.model, d, jp, None, pwp, body_id)

        d.qpos[:2] = q - eps * qd
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        pwm = d.xpos[body_id] + d.xmat[body_id].reshape(3, 3) @ p_local
        jm = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jac(self.model, d, jm, None, pwm, body_id)

        jdot_qd = ((jp[:2, :2] - jm[:2, :2]) / (2.0 * eps)) @ qd
        return J, jdot_qd

    def _build_constraints(self, env: FactoryArmEnv) -> tuple[np.ndarray, np.ndarray]:
        """선형 안전 제약 A @ tau >= b 를 구성합니다."""
        if self.use_nominal_model and self._nom_model is not None and self._nom_data is not None:
            model, data = self._nom_model, self._nom_data
            # 실제 플랜트 섭동(질량/마찰/페이로드)은 모르는 상태를 가정하고 명목 건강도·장애물 위치만 동기화합니다.
            h_idx = float(np.clip(env.health_index, 0.1, 1.0))
            model.actuator_gear[:, 0] = BASE_GEAR * (0.45 + 0.55 * h_idx)
            model.dof_damping[:] = BASE_DAMPING * (1.0 + (1.0 - h_idx) * 1.0)
            data.qpos[:] = env.data.qpos[:]
            data.qvel[:] = env.data.qvel[:]
            data.mocap_pos[:] = env.data.mocap_pos[:]
            mujoco.mj_forward(model, data)
        else:
            model, data = env.model, env.data
            mujoco.mj_forward(model, data)

        M = np.zeros((model.nv, model.nv), dtype=np.float64)
        mujoco.mj_fullM(model, data, M)
        M_inv = np.linalg.inv(M[:2, :2])

        f_net = data.qfrc_passive[:2] - data.qfrc_bias[:2]
        qacc_drift = M_inv @ f_net
        q = data.qpos[:2].copy()
        qd = data.qvel[:2].copy()

        A_rows: list[np.ndarray] = []
        b_vals: list[float] = []
        d_max = self.robust_disturbance_bound

        # 1) 전 링크·엘보 캡 형상 최근접점 기반 2차 HOCBF
        if env.obstacle_enabled:
            k_sum = self.obs_k1 + self.obs_k2
            k_prod = self.obs_k1 * self.obs_k2
            margin = self.surface_margin_m + self.extra_margin_m
            fromto = np.zeros(6, dtype=np.float64)
            for gid in self.arm_geom_ids:
                d_signed = float(mujoco.mj_geomDistance(model, data, gid, self.obs_geom_id, 2.0, fromto))
                p_arm = fromto[:3].copy()
                p_obs = fromto[3:].copy()
                diff = p_arm[:2] - p_obs[:2]
                norm_d = float(np.linalg.norm(diff))
                if d_signed > 1e-9 and norm_d > 1e-9:
                    n = diff / norm_d
                elif d_signed < -1e-9 and norm_d > 1e-9:
                    # 겹침 시 fromto(p_arm - p_obs)가 장애물 중심을 향하므로 부호를 반전합니다.
                    n = -diff / norm_d
                else:
                    vec = p_arm[:2] - env.obs_xy[:2]
                    n = vec / max(float(np.linalg.norm(vec)), 1e-9)

                body_id = int(model.geom_bodyid[gid])
                r_body = data.xmat[body_id].reshape(3, 3)
                p_local = r_body.T @ (p_arm - data.xpos[body_id])
                J, jdot_qd = self._point_jac_and_jdot_qd(body_id, p_local, q, qd)

                v = J @ qd
                h = d_signed - margin
                h_dot = float(np.dot(n, v))
                a_row = (n @ J) @ M_inv
                drift = float(np.dot(n, J @ qacc_drift + jdot_qd))
                robust_tighten = float(np.linalg.norm(J.T @ n)) * d_max if d_max > 0.0 else 0.0
                rhs = -(drift + k_sum * h_dot + k_prod * h) + robust_tighten
                A_rows.append(a_row)
                b_vals.append(rhs)

        # 2) 관절 각도 한계 2차 HOCBF
        jk_sum = self.joint_k1 + self.joint_k2
        jk_prod = self.joint_k1 * self.joint_k2
        for i in range(2):
            h_lo = float(q[i] - self.q_min[i])
            A_rows.append(M_inv[i].copy())
            b_vals.append(-(float(qacc_drift[i]) + jk_sum * float(qd[i]) + jk_prod * h_lo) + d_max)
            h_hi = float(self.q_max[i] - q[i])
            A_rows.append(-M_inv[i].copy())
            b_vals.append(-(float(-qacc_drift[i]) - jk_sum * float(qd[i]) + jk_prod * h_hi) + d_max)

        # 3) 관절 속도 한계 1차 CBF
        for i in range(2):
            A_rows.append(M_inv[i].copy())
            b_vals.append(-float(qacc_drift[i]) - self.vel_k * float(qd[i] + self.qd_max) + d_max)
            A_rows.append(-M_inv[i].copy())
            b_vals.append(float(qacc_drift[i]) - self.vel_k * float(self.qd_max - qd[i]) + d_max)

        A = np.vstack(A_rows)
        b = np.asarray(b_vals, dtype=np.float64)
        norms = np.linalg.norm(A, axis=1)
        valid = norms > 1e-8
        A = A[valid] / norms[valid, None]
        b = b[valid] / norms[valid]
        return A, b

    def filter_torque(self, env: FactoryArmEnv, tau_nom: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        t0 = time.perf_counter()
        tau_max = env.tau_max
        tn = np.clip(np.asarray(tau_nom, dtype=np.float64), -tau_max, tau_max)
        A, b = self._build_constraints(env)

        if np.all(A @ tn >= b - 1e-6):
            return tn, {
                "cbf_intervened": False,
                "intervention_norm": 0.0,
                "slack": 0.0,
                "solve_ms": (time.perf_counter() - t0) * 1000.0,
            }

        A_u = A * tau_max[None, :]
        u_nom = tn / np.maximum(tau_max, 1e-6)
        m_rows = A_u.shape[0]
        A_ext = np.hstack([A_u, np.ones((m_rows, 1), dtype=np.float64)])

        def obj(z: np.ndarray) -> float:
            diff = z[:2] - u_nom
            return float(np.dot(diff, diff) + 500.0 * (z[2] ** 2) + 50.0 * z[2])

        def grad(z: np.ndarray) -> np.ndarray:
            return np.array([2.0 * (z[0] - u_nom[0]), 2.0 * (z[1] - u_nom[1]), 1000.0 * z[2] + 50.0])

        cons = {
            "type": "ineq",
            "fun": lambda z: A_ext @ z - b,
            "jac": lambda _z: A_ext,
        }
        bounds = [(-1.0, 1.0), (-1.0, 1.0), (0.0, 1e3)]
        init_slack = float(max(0.0, np.max(b))) + 0.1
        z0 = np.array([0.0, 0.0, init_slack], dtype=np.float64)

        res = minimize(
            obj,
            z0,
            jac=grad,
            method="SLSQP",
            bounds=bounds,
            constraints=[cons],
            options={"ftol": 1e-7, "maxiter": self.maxiter},
        )
        if res.success and np.all(np.isfinite(res.x)):
            u_safe = np.clip(res.x[:2], -1.0, 1.0)
            slack_val = float(max(0.0, res.x[2]))
        else:
            # 보조 경로: 위반량이 가장 큰 제약의 법선 방향으로 최대 안전 토크 선택
            worst = int(np.argmax(b - A_u @ u_nom))
            u_safe = np.clip(np.sign(A_u[worst]), -1.0, 1.0)
            slack_val = float(max(0.0, np.max(b - A_u @ u_safe)))

        tau_safe = u_safe * tau_max
        diff_norm = float(np.linalg.norm(tau_safe - tn))
        return tau_safe, {
            "cbf_intervened": diff_norm > 1e-3,
            "intervention_norm": round(diff_norm, 4),
            "slack": round(slack_val, 5),
            "solve_ms": (time.perf_counter() - t0) * 1000.0,
        }
