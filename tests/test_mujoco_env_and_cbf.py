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
        assert max_solve_ms < 25.0
