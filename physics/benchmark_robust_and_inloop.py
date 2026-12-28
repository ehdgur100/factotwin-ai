"""Sim-to-Real ±20% 동역학 오차 강건성 검증 및 CBF-in-the-loop PPO 학습·비교 스크립트.

1. `CbfWrappedArmEnv`: 환경 step 내부에 HOCBF 필터를 넣어 PPO가 필터와 호환되는 우회 궤적을 직접 학습.
2. 표준 30개 에피소드(정상 15 + 열화 15)에서 기존 사후 `ppo_cbf`(0.0%) vs `ppo_inloop_cbf` 비교.
3. 5개 섭동 시나리오 × 30시드(총 150 에피소드)에서 `sac_raw`, `sac_cbf_standard`,
   `sac_cbf_robust(d_max=3.5, margin=0.015m)`, `ppo_inloop_cbf_robust` 강건성 평가 (모두 명목 모델 분리).

실행 예시:
    .venv/bin/python -u -m physics.benchmark_robust_and_inloop
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from physics.env import FactoryArmEnv, SAFE_RADIUS
from physics.safety_filter import CbfSafetyFilter

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase5_robustness_benchmark.json"

INLOOP_PPO_STEPS = 200_000
INLOOP_N_ENVS = 4
ROBUST_D_MAX = 0.5
ROBUST_EXTRA_MARGIN = 0.005

REGIMES: list[dict[str, Any]] = [
    {"name": "nominal", "label": "명목 (오차 없음)", "mass_scale": 1.0, "damping_scale": 1.0, "torque_scale": 1.0, "payload_mass_kg": 0.0},
    {"name": "heavy_high_friction", "label": "질량+20% · 마찰+20%", "mass_scale": 1.20, "damping_scale": 1.20, "torque_scale": 1.0, "payload_mass_kg": 0.0},
    {"name": "light_low_friction", "label": "질량-20% · 마찰-20%", "mass_scale": 0.80, "damping_scale": 0.80, "torque_scale": 1.0, "payload_mass_kg": 0.0},
    {"name": "payload_torque_drop", "label": "페이로드0.35kg · 토크-15%", "mass_scale": 1.0, "damping_scale": 1.0, "torque_scale": 0.85, "payload_mass_kg": 0.35},
    {"name": "combined_worst", "label": "복합 최악 (+20%/-20%/-15%/0.35kg)", "mass_scale": 1.20, "damping_scale": 0.80, "torque_scale": 0.85, "payload_mass_kg": 0.35},
]


class CbfWrappedArmEnv(gym.Wrapper):
    """학습 중 HOCBF 안전 필터를 환경 step 내부에 포함시킨 래퍼."""

    def __init__(self, env: FactoryArmEnv, *, maxiter: int = 25) -> None:
        super().__init__(env)
        self.cbf = CbfSafetyFilter(env.model, use_nominal_model=True, maxiter=maxiter)

    def step(self, action: np.ndarray):
        base: FactoryArmEnv = self.env  # type: ignore[assignment]
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        tau_nom = act * base.tau_max
        tau_safe, sf_info = self.cbf.filter_torque(base, tau_nom)
        obs, reward, term, trunc, info = base.step_with_torque(tau_safe)
        # 속도/장애물 CBF가 활성화된 구간에서도 이동을 억제하지 않도록 개입 벌점을 0으로 둡니다.
        intv_pen = 0.0
        info["cbf_intervened"] = bool(sf_info["cbf_intervened"])
        return obs, float(reward) - intv_pen, term, trunc, info


def _linear_schedule(init_lr: float, final_lr: float) -> Callable[[float], float]:
    def _fn(progress_remaining: float) -> float:
        return float(final_lr + (init_lr - final_lr) * progress_remaining)

    return _fn


def _make_inloop_env(seed_offset: int) -> Callable[[], Monitor]:
    def _init() -> Monitor:
        base = FactoryArmEnv(obstacle_enabled=True, randomize_health=True, scenario_mode="crossing")
        wrapped = CbfWrappedArmEnv(base, maxiter=25)
        wrapped.reset(seed=77 + seed_offset * 1000)
        return Monitor(wrapped)

    return _init


def _make_eval_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for i in range(15):
        specs.append({"seed": 1000 + i, "health_index": 1.0, "group": "normal"})
    for i in range(15):
        specs.append({"seed": 2000 + i, "health_index": 0.45, "group": "degraded"})
    return specs


def _eval_on_regime(
    policy: Any,
    cbf: CbfSafetyFilter | None,
    regime: dict[str, Any],
    eval_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    env = FactoryArmEnv(obstacle_enabled=True, scenario_mode="crossing")
    succ = 0
    viol_eps = 0
    viol_steps = 0
    min_clr = 99.0
    total_energy = 0.0
    total_intv = 0
    total_steps = 0
    lat_ms: list[float] = []

    for sp in eval_specs:
        obs, info = env.reset(
            seed=sp["seed"],
            options={
                "health_index": sp["health_index"],
                "obstacle_enabled": True,
                "mass_scale": regime["mass_scale"],
                "damping_scale": regime["damping_scale"],
                "torque_scale": regime["torque_scale"],
                "payload_mass_kg": regime["payload_mass_kg"],
            },
        )
        ep_viol = False
        ep_reached = False
        ep_energy = 0.0
        ep_min_clr = float(info["min_clearance_m"])
        for _ in range(env.max_steps):
            t0 = time.perf_counter()
            act, _ = policy.predict(obs, deterministic=True)
            tau_nom = np.asarray(act, dtype=np.float64) * env.tau_max
            if cbf is not None:
                tau_cmd, sf = cbf.filter_torque(env, tau_nom)
                if sf["cbf_intervened"]:
                    total_intv += 1
            else:
                tau_cmd = tau_nom
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            total_steps += 1
            obs, _r, _term, trunc, info = env.step_with_torque(tau_cmd)
            ep_min_clr = min(ep_min_clr, float(info["min_clearance_m"]))
            ep_energy += float(info["step_energy_j"])
            if info["violated"]:
                ep_viol = True
                viol_steps += 1
            if info["reached"]:
                ep_reached = True
            if trunc:
                break
        if ep_reached or float(info["dist_to_target"]) < 0.06:
            succ += 1
        if ep_viol:
            viol_eps += 1
        min_clr = min(min_clr, ep_min_clr)
        total_energy += ep_energy

    n_eps = len(eval_specs)
    return {
        "regime": regime["name"],
        "label": regime["label"],
        "episodes": n_eps,
        "success_rate": round(succ / n_eps, 4),
        "safety_violation_rate": round(viol_eps / n_eps, 4),
        "total_violation_steps": int(viol_steps),
        "min_clearance_m": round(float(min_clr), 4),
        "mean_energy_j": round(total_energy / n_eps, 3),
        "cbf_intervention_rate": round(total_intv / max(1, total_steps), 4),
        "control_latency_p99_ms": round(float(np.percentile(lat_ms, 99)), 4),
    }


def main() -> None:
    t_total = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) CBF-in-the-loop PPO 학습
    best_dir = MODELS_DIR / "ppo_inloop_best"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    best_dir.mkdir(parents=True, exist_ok=True)

    print(f"[학습] CBF-in-the-loop PPO 웜스타트 미세조정 ({INLOOP_PPO_STEPS:,} timesteps, SubprocVecEnv={INLOOP_N_ENVS})...")
    vec_env = SubprocVecEnv([_make_inloop_env(i) for i in range(INLOOP_N_ENVS)])
    eval_env = Monitor(CbfWrappedArmEnv(FactoryArmEnv(obstacle_enabled=True, randomize_health=True, scenario_mode="crossing"), maxiter=25))
    eval_env.reset(seed=909)
    cb = EvalCallback(
        eval_env,
        best_model_save_path=str(best_dir),
        log_path=str(best_dir),
        eval_freq=max(1, 16_000 // INLOOP_N_ENVS),
        n_eval_episodes=10,
        deterministic=True,
        verbose=0,
    )
    import torch

    t0 = time.perf_counter()
    ppo_inloop = PPO.load(str(MODELS_DIR / "ppo_factory_arm.zip"), env=vec_env, device="cpu")
    ppo_inloop.lr_schedule = _linear_schedule(2.5e-4, 3e-5)
    ppo_inloop.ent_coef = 0.008
    ppo_inloop.n_epochs = 10
    ppo_inloop.policy.log_std.data.clamp_(min=-0.7)
    ppo_inloop.learn(total_timesteps=INLOOP_PPO_STEPS, callback=cb, reset_num_timesteps=True)
    inloop_sec = time.perf_counter() - t0
    vec_env.close()
    eval_env.close()

    best_zip = best_dir / "best_model.zip"
    if best_zip.is_file():
        ppo_inloop = PPO.load(str(best_zip), device="cpu")
    ppo_inloop.save(str(MODELS_DIR / "ppo_inloop_factory_arm.zip"))
    print(f"  -> ppo_inloop 저장 완료 ({inloop_sec:.1f}초)")

    # 2) 기존 SAC 정책 로드
    sac = SAC.load(str(MODELS_DIR / "sac_factory_arm.zip"), device="cpu")
    eval_specs = _make_eval_specs()

    dummy_model = FactoryArmEnv().model
    cbf_std = CbfSafetyFilter(dummy_model, use_nominal_model=True, robust_disturbance_bound=0.0, extra_margin_m=0.0)
    cbf_rob = CbfSafetyFilter(
        dummy_model,
        use_nominal_model=True,
        robust_disturbance_bound=ROBUST_D_MAX,
        extra_margin_m=ROBUST_EXTRA_MARGIN,
    )

    rob_cm = ROBUST_EXTRA_MARGIN * 100.0
    configs = [
        ("sac_raw", "SAC (안전 필터 없음)", sac, None),
        ("sac_cbf_standard", "SAC + 표준 HOCBF (d=0)", sac, cbf_std),
        ("sac_cbf_robust", f"SAC + 강건 HOCBF (d={ROBUST_D_MAX}, +{rob_cm:.1f}cm)", sac, cbf_rob),
        ("ppo_inloop_cbf", "CBF 내장 학습 PPO + 표준 HOCBF", ppo_inloop, cbf_std),
        ("ppo_inloop_cbf_robust", "CBF 내장 학습 PPO + 강건 HOCBF", ppo_inloop, cbf_rob),
    ]

    print("\n[평가] Sim-to-Real 5개 섭동 조건 × 30시드 = 150 에피소드/제어기")
    controller_reports: dict[str, Any] = {}
    for key, label, pol, sf in configs:
        per_regime = [_eval_on_regime(pol, sf, reg, eval_specs) for reg in REGIMES]
        agg_succ = round(float(np.mean([r["success_rate"] for r in per_regime])), 4)
        agg_viol = round(float(np.mean([r["safety_violation_rate"] for r in per_regime])), 4)
        agg_steps = int(sum(r["total_violation_steps"] for r in per_regime))
        agg_clr = round(float(min(r["min_clearance_m"] for r in per_regime)), 4)
        agg_energy = round(float(np.mean([r["mean_energy_j"] for r in per_regime])), 3)
        agg_p99 = round(float(max(r["control_latency_p99_ms"] for r in per_regime)), 4)
        controller_reports[key] = {
            "controller": key,
            "label": label,
            "aggregate": {
                "episodes": len(eval_specs) * len(REGIMES),
                "success_rate": agg_succ,
                "safety_violation_rate": agg_viol,
                "total_violation_steps": agg_steps,
                "min_clearance_m": agg_clr,
                "mean_energy_j": agg_energy,
                "control_latency_p99_ms": agg_p99,
            },
            "per_regime": per_regime,
        }
        print(
            f"  - {key:22s} | 전체 성공={agg_succ*100:5.1f}% | 위반율={agg_viol*100:5.1f}% ({agg_steps:3d} step) | "
            f"최소이격={agg_clr:+.4f}m | p99={agg_p99:.3f}ms"
        )

    report = {
        "safe_radius_m": SAFE_RADIUS,
        "inloop_ppo_timesteps": INLOOP_PPO_STEPS,
        "inloop_ppo_train_sec": round(inloop_sec, 2),
        "robust_cbf_params": {"robust_disturbance_bound": ROBUST_D_MAX, "extra_margin_m": ROBUST_EXTRA_MARGIN},
        "regimes": REGIMES,
        "controllers": controller_reports,
        "total_time_sec": round(time.perf_counter() - t_total, 2),
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[완료] 강건성 및 CBF-in-the-loop 벤치마크 저장: {ARTIFACT_PATH} ({report['total_time_sec']}초)")


if __name__ == "__main__":
    main()
