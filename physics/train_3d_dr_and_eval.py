"""3-DOF 공간 로봇팔 + 이동 장애물 도메인 랜덤화 SAC(sac3d_dr_cbf) 미세조정 및 120 에피소드 강건성 평가.

설계:
- CbfWrappedArm3DEnv: 환경 step 내부에 강건 시간가변 HOCBF-QP(d=1.0, +1.6cm)와 ±20% 질량·마찰 랜덤화를 포함.
- 검증 시드(7000..7011)는 공식 테스트 시드(3000..3014, 4000..4014)와 완전히 분리.
- 기존 docs/artifacts/phase5_3d_moving_benchmark.json의 명목 6종 결과표를 보존하며 robustness_3d 섹션을 갱신.

실행 예시:
    .venv/bin/python -u -m physics.train_3d_dr_and_eval
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from physics.benchmark_3d import _make_eval_specs
from physics.env_3d import FactoryArm3DEnv
from physics.eval_3d_robustness import REGIMES_3D, _eval_3d_regime
from physics.safety_filter_3d import CbfSafetyFilter3D

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase5_3d_moving_benchmark.json"

ROBUST_3D_D_MAX = 1.0
ROBUST_3D_EXTRA_MARGIN = 0.016
DR_3D_STEPS = 40_000


class CbfWrappedArm3DEnv(gym.Wrapper):
    """강건 시간가변 HOCBF-QP와 ±20% 동역학 랜덤화를 내장한 3-DOF 래퍼."""

    def __init__(
        self,
        env: FactoryArm3DEnv,
        *,
        d_max: float = ROBUST_3D_D_MAX,
        extra_margin_m: float = ROBUST_3D_EXTRA_MARGIN,
        randomize_dynamics: bool = False,
        maxiter: int = 25,
    ) -> None:
        super().__init__(env)
        self.cbf = CbfSafetyFilter3D(
            env.model,
            use_nominal_model=True,
            robust_disturbance_bound=d_max,
            extra_margin_m=extra_margin_m,
            maxiter=maxiter,
        )
        self.randomize_dynamics = randomize_dynamics

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        opts = dict(options) if options is not None else {}
        if self.randomize_dynamics:
            rng = np.random.default_rng(seed) if seed is not None else self.env.unwrapped.np_random
            opts.setdefault("mass_scale", float(rng.uniform(0.80, 1.20)))
            opts.setdefault("damping_scale", float(rng.uniform(0.80, 1.20)))
        return self.env.reset(seed=seed, options=opts)

    def step(self, action: np.ndarray):
        base: FactoryArm3DEnv = self.env  # type: ignore[assignment]
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        tau_nom = act * base.tau_max
        tau_safe, sf = self.cbf.filter_torque(base, tau_nom)
        u_safe = np.clip(tau_safe / np.maximum(base.tau_max, 1e-6), -1.0, 1.0)
        obs, reward, term, trunc, info = base.step_with_torque(tau_safe)
        # 과보수 영역에서 안전 투영 방향과 일치하는 행동을 학습하도록 완만한 정렬 벌점 부여
        proj_pen = 0.06 * float(np.mean((u_safe - act) ** 2))
        info["cbf_intervened"] = bool(sf["cbf_intervened"])
        return obs, float(reward) - proj_pen, term, trunc, info


class _SeededPerturbed3DEvalEnv(gym.Env):
    """고정 검증 시드(7000..7011, 테스트 시드와 분리)에서 섭동 4조건을 순환 평가하는 환경."""

    def __init__(self) -> None:
        super().__init__()
        self._inner = CbfWrappedArm3DEnv(
            FactoryArm3DEnv(obstacle_enabled=True, moving_obstacle=True, randomize_health=False),
            d_max=ROBUST_3D_D_MAX,
            extra_margin_m=ROBUST_3D_EXTRA_MARGIN,
            randomize_dynamics=False,
        )
        self.observation_space = self._inner.observation_space
        self.action_space = self._inner.action_space
        self._idx = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        k = self._idx % 12
        self._idx += 1
        reg = REGIMES_3D[k % len(REGIMES_3D)]
        health = 1.0 if (k % 2 == 0) else 0.45
        return self._inner.reset(
            seed=7000 + k,
            options={
                "health_index": health,
                "obstacle_enabled": True,
                "moving_obstacle": True,
                "mass_scale": reg["mass_scale"],
                "damping_scale": reg["damping_scale"],
            },
        )

    def step(self, action):
        return self._inner.step(action)

    def close(self):
        self._inner.close()


def _run_aggregate(policy: SAC, sf: CbfSafetyFilter3D | None, specs: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_reg = [_eval_3d_regime(policy, sf, reg, specs) for reg in REGIMES_3D]
    agg = {
        "episodes": len(specs) * len(REGIMES_3D),
        "success_rate": round(float(np.mean([r["success_rate"] for r in per_reg])), 4),
        "safety_violation_rate": round(float(np.mean([r["safety_violation_rate"] for r in per_reg])), 4),
        "total_violation_steps": int(sum(r["total_violation_steps"] for r in per_reg)),
        "min_clearance_m": round(float(min(r["min_clearance_m"] for r in per_reg)), 4),
        "mean_energy_j": round(float(np.mean([r["mean_energy_j"] for r in per_reg])), 3),
        "control_latency_p99_ms": round(float(max(r["control_latency_p99_ms"] for r in per_reg)), 4),
    }
    return agg, per_reg


def main() -> None:
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    sac_base = SAC.load(str(MODELS_DIR / "sac_arm3d.zip"), device="cpu")

    best_dir = MODELS_DIR / "sac_arm3d_dr_best"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    best_dir.mkdir(parents=True, exist_ok=True)

    train_env = Monitor(
        CbfWrappedArm3DEnv(
            FactoryArm3DEnv(obstacle_enabled=True, moving_obstacle=True, randomize_health=True),
            d_max=ROBUST_3D_D_MAX,
            extra_margin_m=ROBUST_3D_EXTRA_MARGIN,
            randomize_dynamics=True,
        )
    )
    train_env.reset(seed=2026)
    eval_env = Monitor(_SeededPerturbed3DEvalEnv())
    eval_env.reset(seed=7000)
    base_mean, _ = evaluate_policy(sac_base, eval_env, n_eval_episodes=12, deterministic=True)
    print(f"[기준] 기존 sac_arm3d 검증 보상(시드 7000..7011, 강건 HOCBF 포함)={base_mean:.2f}")

    # 다음 평가 주기가 항상 검증 시드 7000부터 순환하도록 인덱스 초기화
    eval_env.unwrapped._idx = 0  # type: ignore[attr-defined]
    cb = EvalCallback(
        eval_env,
        best_model_save_path=str(best_dir),
        log_path=str(best_dir),
        eval_freq=5_000,
        n_eval_episodes=12,
        deterministic=True,
        verbose=1,
    )

    print(f"[학습] 3D 도메인 랜덤화 SAC 미세조정 ({DR_3D_STEPS:,} timesteps, d={ROBUST_3D_D_MAX}, +{ROBUST_3D_EXTRA_MARGIN*100:.1f}cm)...")
    t_tr = time.perf_counter()
    sac_dr = SAC.load(str(MODELS_DIR / "sac_arm3d.zip"), env=train_env, device="cpu", learning_rate=1.5e-4)
    sac_dr.learning_starts = 1_000
    sac_dr.learn(total_timesteps=DR_3D_STEPS, callback=cb, reset_num_timesteps=True)
    train_sec = time.perf_counter() - t_tr
    train_env.close()

    selected_src = "sac_base_fallback"
    if (best_dir / "best_model.zip").is_file():
        cand = SAC.load(str(best_dir / "best_model.zip"), device="cpu")
        eval_env.unwrapped._idx = 0  # type: ignore[attr-defined]
        cand_mean, _ = evaluate_policy(cand, eval_env, n_eval_episodes=12, deterministic=True)
        print(f"  -> 3D DR 최적 보상={cand_mean:.2f} vs 기존 기준={base_mean:.2f}")
        if cand_mean >= base_mean:
            sac_dr = cand
            selected_src = "sac3d_dr_best"
        else:
            sac_dr = sac_base
    eval_env.close()
    sac_dr.save(str(MODELS_DIR / "sac_arm3d_dr.zip"))
    print(f"  -> models/sac_arm3d_dr.zip 저장 완료 ({selected_src}, {train_sec:.1f}초)")

    # 120 에피소드(4조건 × 30시드) 비교 평가
    print("\n[평가] 3D Sim-to-Real ±20% 섭동 120 에피소드 비교")
    specs = _make_eval_specs()
    dummy_model = FactoryArm3DEnv().model
    cbf_std = CbfSafetyFilter3D(dummy_model, use_nominal_model=True, robust_disturbance_bound=0.0, extra_margin_m=0.0)
    cbf_rob = CbfSafetyFilter3D(
        dummy_model,
        use_nominal_model=True,
        robust_disturbance_bound=ROBUST_3D_D_MAX,
        extra_margin_m=ROBUST_3D_EXTRA_MARGIN,
    )

    configs = [
        ("sac3d_raw", "3D SAC (안전 필터 없음)", sac_base, None),
        ("sac3d_cbf_standard", "3D SAC + 표준 시간가변 HOCBF (d=0)", sac_base, cbf_std),
        (
            "sac3d_cbf_robust",
            f"3D SAC + 강건 시간가변 HOCBF (d={ROBUST_3D_D_MAX}, +{ROBUST_3D_EXTRA_MARGIN*100:.1f}cm)",
            sac_base,
            cbf_rob,
        ),
        (
            "sac3d_dr_cbf_robust",
            f"도메인 랜덤화 3D SAC + 강건 시간가변 HOCBF (d={ROBUST_3D_D_MAX}, +{ROBUST_3D_EXTRA_MARGIN*100:.1f}cm)",
            sac_dr,
            cbf_rob,
        ),
    ]
    ctrl_map: dict[str, Any] = {}
    for key, label, pol, sf in configs:
        agg, per_reg = _run_aggregate(pol, sf, specs)
        ctrl_map[key] = {"controller": key, "label": label, "aggregate": agg, "per_regime": per_reg}
        print(
            f"  - {key:22s} | 성공={agg['success_rate']*100:5.1f}% | 위반율={agg['safety_violation_rate']*100:5.1f}% "
            f"({agg['total_violation_steps']:3d} step) | 최소이격={agg['min_clearance_m']:+.4f}m | p99={agg['control_latency_p99_ms']:.3f}ms"
        )

    existing = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    existing["robustness_3d"] = {
        "robust_cbf_params": {
            "robust_disturbance_bound": ROBUST_3D_D_MAX,
            "extra_margin_m": ROBUST_3D_EXTRA_MARGIN,
        },
        "sac3d_dr_timesteps": DR_3D_STEPS,
        "sac3d_dr_train_sec": round(train_sec, 2),
        "sac3d_dr_selected_source": selected_src,
        "regimes": REGIMES_3D,
        "controllers": ctrl_map,
        "eval_time_sec": round(time.perf_counter() - t0, 2),
    }
    ARTIFACT_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[완료] 3D DR 강건성 결과 반영: {ARTIFACT_PATH} ({existing['robustness_3d']['eval_time_sec']}초)")


if __name__ == "__main__":
    main()
