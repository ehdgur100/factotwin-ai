"""MuJoCo 3-DOF 공간 로봇팔용 3D 작업공간 PD 제어기 및 시간 가변 HOCBF-QP 안전 필터.

이동 장애물의 해석적 (pos, vel, acc)와 바닥 높이(z >= FLOOR_Z_MIN), 관절 각도/속도 한계를
토크에 대한 선형 부등식 A @ tau >= b 로 변환해 SLSQP로 투영합니다.
"""

from __future__ import annotations

import time
from typing import Any

import mujoco
import numpy as np
from scipy.optimize import minimize

from physics.env_3d import (
    BASE_DAMPING_3D,
    BASE_GEAR_3D,
    FLOOR_Z_MIN,
    FactoryArm3DEnv,
    MJCF_3D_PATH,
    QD_MAX_3D,
    SAFE_RADIUS_3D,
)


class Pd3DController:
    """중력·코리올리 보상 기반 3D 작업공간 PD 제어기 (장애물 회피 없음)."""

    def __init__(self, kp: float = 135.0, kd: float = 18.0, joint_kd: float = 2.8) -> None:
        self.kp = kp
        self.kd = kd
        self.joint_kd = joint_kd

    def act_torque(self, env: FactoryArm3DEnv) -> np.ndarray:
        model, data = env.model, env.data
        mujoco.mj_forward(model, data)
        ee = data.site_xpos[env.ee_site_id]
        err = env.target_xyz - ee
        jacp = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jacSite(model, data, jacp, None, env.ee_site_id)
        J = jacp[:, :3]
        qd = data.qvel[:3]
        v_ee = J @ qd
        f_task = self.kp * err - self.kd * v_ee
        tau = J.T @ f_task - self.joint_kd * qd + (data.qfrc_bias[:3] - data.qfrc_passive[:3])
        return np.clip(tau, -env.tau_max, env.tau_max)


class CbfSafetyFilter3D:
    """3-DOF 공간 로봇팔용 시간 가변(이동 장애물) 전 링크 형상 거리 HOCBF-QP 토크 안전 필터."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        safe_radius: float = SAFE_RADIUS_3D,
        surface_margin_m: float = 0.015,
        obs_k1: float = 4.5,
        obs_k2: float = 5.5,
        floor_k1: float = 5.0,
        floor_k2: float = 6.0,
        joint_k1: float = 5.0,
        joint_k2: float = 6.0,
        vel_k: float = 7.0,
        qd_max: float = QD_MAX_3D,
        use_nominal_model: bool = True,
        robust_disturbance_bound: float = 0.0,
        extra_margin_m: float = 0.0,
        maxiter: int = 55,
    ) -> None:
        self.use_nominal_model = use_nominal_model
        self.robust_disturbance_bound = float(max(0.0, robust_disturbance_bound))
        self.extra_margin_m = float(max(0.0, extra_margin_m))
        self.surface_margin_m = float(max(0.0, surface_margin_m))
        self.maxiter = int(maxiter)

        if use_nominal_model:
            self._nom_model = mujoco.MjModel.from_xml_path(str(MJCF_3D_PATH))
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
        self.floor_k1 = floor_k1
        self.floor_k2 = floor_k2
        self.joint_k1 = joint_k1
        self.joint_k2 = joint_k2
        self.vel_k = vel_k
        self.qd_max = qd_max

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
        self.q_min = self.model.jnt_range[:3, 0].copy() + 0.05
        self.q_max = self.model.jnt_range[:3, 1].copy() - 0.05

    def _site_jac_and_jdot_qd(self, site_id: int, q: np.ndarray, qd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        eps = 1e-5
        d = self._scratch
        d.qpos[:3] = q
        d.qvel[:3] = qd
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        pos = d.site_xpos[site_id].copy()
        jac = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, d, jac, None, site_id)
        J = jac[:, :3].copy()

        d.qpos[:3] = q + eps * qd
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        jp = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, d, jp, None, site_id)

        d.qpos[:3] = q - eps * qd
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        jm = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, d, jm, None, site_id)

        jdot_qd = ((jp[:, :3] - jm[:, :3]) / (2.0 * eps)) @ qd
        return pos, J, jdot_qd

    def _point_jac_and_jdot_qd(
        self,
        body_id: int,
        p_local: np.ndarray,
        q: np.ndarray,
        qd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        eps = 1e-5
        d = self._scratch
        d.qpos[:3] = q
        d.qvel[:3] = qd
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        pw = d.xpos[body_id] + d.xmat[body_id].reshape(3, 3) @ p_local
        jac = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jac(self.model, d, jac, None, pw, body_id)
        J = jac[:, :3].copy()

        d.qpos[:3] = q + eps * qd
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        pwp = d.xpos[body_id] + d.xmat[body_id].reshape(3, 3) @ p_local
        jp = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jac(self.model, d, jp, None, pwp, body_id)

        d.qpos[:3] = q - eps * qd
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        pwm = d.xpos[body_id] + d.xmat[body_id].reshape(3, 3) @ p_local
        jm = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jac(self.model, d, jm, None, pwm, body_id)

        jdot_qd = ((jp[:, :3] - jm[:, :3]) / (2.0 * eps)) @ qd
        return J, jdot_qd

    def _build_constraints(self, env: FactoryArm3DEnv) -> tuple[np.ndarray, np.ndarray]:
        if self.use_nominal_model and self._nom_model is not None and self._nom_data is not None:
            model, data = self._nom_model, self._nom_data
            h_idx = float(np.clip(env.health_index, 0.2, 1.0))
            model.actuator_gear[:, 0] = BASE_GEAR_3D * (0.45 + 0.55 * h_idx)
            model.dof_damping[:] = BASE_DAMPING_3D * (1.0 + (1.0 - h_idx) * 1.0)
            data.qpos[:] = env.data.qpos[:]
            data.qvel[:] = env.data.qvel[:]
            data.mocap_pos[:] = env.data.mocap_pos[:]
            mujoco.mj_forward(model, data)
        else:
            model, data = env.model, env.data
            mujoco.mj_forward(model, data)

        M = np.zeros((model.nv, model.nv), dtype=np.float64)
        mujoco.mj_fullM(model, data, M)
        M_inv = np.linalg.inv(M[:3, :3])
        f_net = data.qfrc_passive[:3] - data.qfrc_bias[:3]
        qacc_drift = M_inv @ f_net
        q = data.qpos[:3].copy()
        qd = data.qvel[:3].copy()

        A_rows: list[np.ndarray] = []
        b_vals: list[float] = []
        d_max = self.robust_disturbance_bound

        k_sum = self.obs_k1 + self.obs_k2
        k_prod = self.obs_k1 * self.obs_k2
        fk_sum = self.floor_k1 + self.floor_k2
        fk_prod = self.floor_k1 * self.floor_k2
        margin = self.surface_margin_m + self.extra_margin_m

        # 1) 시간 가변(이동 장애물) 전 링크·엘보 캡 형상 최근접점 기반 2차 HOCBF
        if env.obstacle_enabled:
            fromto = np.zeros(6, dtype=np.float64)
            for gid in self.arm_geom_ids:
                d_signed = float(mujoco.mj_geomDistance(model, data, gid, self.obs_geom_id, 2.0, fromto))
                p_arm = fromto[:3].copy()
                p_obs = fromto[3:].copy()
                diff = p_arm - p_obs
                norm_d = float(np.linalg.norm(diff))
                if d_signed > 1e-9 and norm_d > 1e-9:
                    n = diff / norm_d
                elif d_signed < -1e-9 and norm_d > 1e-9:
                    n = -diff / norm_d
                else:
                    vec = p_arm - env.obs_pos
                    n = vec / max(float(np.linalg.norm(vec)), 1e-9)

                body_id = int(model.geom_bodyid[gid])
                r_body = data.xmat[body_id].reshape(3, 3)
                p_local = r_body.T @ (p_arm - data.xpos[body_id])
                J, jdot_qd = self._point_jac_and_jdot_qd(body_id, p_local, q, qd)

                v_rel = (J @ qd) - env.obs_vel
                acc_base = J @ qacc_drift + jdot_qd
                h = d_signed - margin
                h_dot = float(np.dot(n, v_rel))
                a_row = (n @ J) @ M_inv
                drift = float(np.dot(n, acc_base - env.obs_acc))
                tight = float(np.linalg.norm(J.T @ n)) * d_max if d_max > 0.0 else 0.0
                A_rows.append(a_row)
                b_vals.append(-(drift + k_sum * h_dot + k_prod * h) + tight)

        # 2) 작업대 바닥 충돌 방지 2차 HOCBF (z >= FLOOR_Z_MIN)
        for sid in self.site_ids:
            pos, J, jdot_qd = self._site_jac_and_jdot_qd(sid, q, qd)
            v = J @ qd
            acc_base = J @ qacc_drift + jdot_qd
            hz = float(pos[2] - FLOOR_Z_MIN)
            hz_dot = float(v[2])
            az_row = J[2] @ M_inv
            z_tight = float(np.linalg.norm(J[2])) * d_max if d_max > 0.0 else 0.0
            A_rows.append(az_row)
            b_vals.append(-(float(acc_base[2]) + fk_sum * hz_dot + fk_prod * hz) + z_tight)

        # 3) 관절 각도 한계 2차 HOCBF
        jk_sum = self.joint_k1 + self.joint_k2
        jk_prod = self.joint_k1 * self.joint_k2
        for i in range(3):
            h_lo = float(q[i] - self.q_min[i])
            A_rows.append(M_inv[i].copy())
            b_vals.append(-(float(qacc_drift[i]) + jk_sum * float(qd[i]) + jk_prod * h_lo) + d_max)
            h_hi = float(self.q_max[i] - q[i])
            A_rows.append(-M_inv[i].copy())
            b_vals.append(-(float(-qacc_drift[i]) - jk_sum * float(qd[i]) + jk_prod * h_hi) + d_max)

        # 4) 관절 속도 한계 1차 CBF
        for i in range(3):
            A_rows.append(M_inv[i].copy())
            b_vals.append(-float(qacc_drift[i]) - self.vel_k * float(qd[i] + self.qd_max) + d_max)
            A_rows.append(-M_inv[i].copy())
            b_vals.append(float(qacc_drift[i]) - self.vel_k * float(self.qd_max - qd[i]) + d_max)

        A = np.vstack(A_rows)
        b = np.asarray(b_vals, dtype=np.float64)
        norms = np.linalg.norm(A, axis=1)
        valid = norms > 1e-8
        return A[valid] / norms[valid, None], b[valid] / norms[valid]

    def filter_torque(self, env: FactoryArm3DEnv, tau_nom: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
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
            diff = z[:3] - u_nom
            return float(np.dot(diff, diff) + 500.0 * (z[3] ** 2) + 50.0 * z[3])

        def grad(z: np.ndarray) -> np.ndarray:
            g = np.empty(4, dtype=np.float64)
            g[:3] = 2.0 * (z[:3] - u_nom)
            g[3] = 1000.0 * z[3] + 50.0
            return g

        cons = {"type": "ineq", "fun": lambda z: A_ext @ z - b, "jac": lambda _z: A_ext}
        bounds = [(-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0), (0.0, 1e3)]
        z0 = np.array([0.0, 0.0, 0.0, float(max(0.0, np.max(b))) + 0.1], dtype=np.float64)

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
            u_safe = np.clip(res.x[:3], -1.0, 1.0)
            slack_val = float(max(0.0, res.x[3]))
        else:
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
