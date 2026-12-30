"""MuJoCo 로봇팔 환경 동역학 및 HOCBF 안전 필터 검증 테스트."""

from __future__ import annotations

import mujoco
import numpy as np

from physics.env import FactoryArmEnv
from physics.safety_filter import CbfSafetyFilter, PdTaskSpaceController


def test_mujoco_dynamics_identity_and_health_derating():
    env = FactoryArmEnv(obstacle_enabled=True, scenario_mode="crossing")
    obs_hi, info_hi = env.reset(seed=1003, options={"health_index": 1.0})
    assert obs_hi.shape == (13,)
    assert np.isfinite(obs_hi).all()

    tau_test = np.array([6.0, -4.0], dtype=np.float64)
    env.data.ctrl[:2] = tau_test / env.tau_max
    mujoco.mj_forward(env.model, env.data)
    M = np.zeros((env.model.nv, env.model.nv), dtype=np.float64)
    mujoco.mj_fullM(env.model, env.data, M)
    qacc_calc = np.linalg.inv(M[:2, :2]) @ (tau_test + env.data.qfrc_passive[:2] - env.data.qfrc_bias[:2])
    assert float(np.max(np.abs(qacc_calc - env.data.qacc[:2]))) < 1e-10

    _obs_lo, info_lo = env.reset(seed=1003, options={"health_index": 0.4})
    assert np.all(info_lo["tau_max"] < info_hi["tau_max"])
    assert info_lo["tau_max"][0] < 0.75 * info_hi["tau_max"][0]


def test_hocbf_prevents_obstacle_intrusion_vs_raw_pd():
    env = FactoryArmEnv(obstacle_enabled=True, scenario_mode="crossing")
    pd_ctrl = PdTaskSpaceController()
    cbf = CbfSafetyFilter(env.model)

    for seed in (1000, 1001, 1003):
        env.reset(seed=seed, options={"health_index": 1.0})
        raw_violations = 0
        for _ in range(env.max_steps):
            _, _, _, _, info = env.step_with_torque(pd_ctrl.act_torque(env))
            raw_violations += int(info["violated"])
        assert raw_violations > 0

        env.reset(seed=seed, options={"health_index": 1.0})
        cbf_violations = 0
        min_clr = 99.0
        max_solve_ms = 0.0
        for _ in range(env.max_steps):
            tau_nom = pd_ctrl.act_torque(env)
            tau_safe, sf = cbf.filter_torque(env, tau_nom)
            max_solve_ms = max(max_solve_ms, sf["solve_ms"])
            _, _, _, _, info = env.step_with_torque(tau_safe)
            cbf_violations += int(info["violated"])
            min_clr = min(min_clr, info["min_clearance_m"])
        assert cbf_violations == 0
        assert min_clr >= -1e-3
        assert np.isfinite(max_solve_ms) and max_solve_ms >= 0.0


def test_full_link_overlap_and_3d_velocity_counterexamples():
    from physics.env_3d import FactoryArm3DEnv

    # 2D 반례: 세 사이트는 안전 반경 밖이나 링크2 캡슐과 원통이 16mm 겹치는 자세
    env2 = FactoryArmEnv(obstacle_enabled=True)
    env2.reset(
        options={
            "q_init": [0.35, -1.2],
            "target_xy": [0.55, 0.45],
            "obs_xy": [0.7033535091122474, 0.0015180378602133449],
        }
    )
    _, _, _, _, info2 = env2.step(np.zeros(2))
    assert info2["min_clearance_m"] <= -0.015
    assert info2["obs_violated"] is True
    assert info2["violated"] is True

    # 3D 반례: 관절 속도 제한(4.0 rad/s) 초과
    env3 = FactoryArm3DEnv(obstacle_enabled=True, moving_obstacle=True)
    env3.reset(seed=3003)
    env3.data.qvel[0] = 5.0
    _, _, _, _, info3 = env3.step(np.zeros(3))
    assert info3["joint_vel_violated"] is True
    assert info3["violated"] is True
