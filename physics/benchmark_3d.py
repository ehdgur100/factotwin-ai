"""3-DOF 공간 로봇팔 + 이동 장애물 6종 제어기 비교 학습·평가 스크립트.

제어기: pd3d_raw, pd3d_cbf, ppo3d_raw, ppo3d_cbf, sac3d_raw, sac3d_cbf
실행 예시:
    .venv/bin/python -u -m physics.benchmark_3d
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from physics.env_3d import FLOOR_Z_MIN, FactoryArm3DEnv, SAFE_RADIUS_3D
from physics.safety_filter_3d import CbfSafetyFilter3D, Pd3DController

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase5_3d_moving_benchmark.json"
SAMPLE_EP_PATH = ROOT_DIR / "docs" / "artifacts" / "phase5_3d_sample_episode.json"

PPO_3D_STEPS = 240_000
SAC_3D_STEPS = 100_000
N_ENVS = 4


def _linear_schedule(init_lr: float, final_lr: float) -> Callable[[float], float]:
    def _fn(progress_remaining: float) -> float:
        return float(final_lr + (init_lr - final_lr) * progress_remaining)

    return _fn


def _make_3d_env(seed_offset: int) -> Callable[[], Monitor]:
    def _init() -> Monitor:
        env = FactoryArm3DEnv(obstacle_enabled=True, moving_obstacle=True, randomize_health=True)
        env.reset(seed=500 + seed_offset * 1000)
        return Monitor(env)

    return _init


def _make_eval_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for i in range(15):
        specs.append({"seed": 3000 + i, "health_index": 1.0, "group": "normal"})
    for i in range(15):
        specs.append({"seed": 4000 + i, "health_index": 0.45, "group": "degraded"})
    return specs


def rollout_3d_episode(
    env: FactoryArm3DEnv,
    *,
    seed: int,
    health_index: float,
    obstacle_enabled: bool,
    moving_obstacle: bool,
    nominal_fn: Callable[[FactoryArm3DEnv, np.ndarray], np.ndarray],
    safety_filter: CbfSafetyFilter3D | None,
    record_frames: bool = False,
) -> dict[str, Any]:
    obs, info = env.reset(
        seed=seed,
        options={
            "health_index": health_index,
            "obstacle_enabled": obstacle_enabled,
            "moving_obstacle": moving_obstacle,
        },
    )
    ever_viol = False
    viol_steps = 0
    min_clr = float(info["min_clearance_m"])
    energy = 0.0
    intv = 0
    ever_reached = False
    lat_ms: list[float] = []
    frames: list[dict[str, Any]] = []

    if record_frames:
        frames.append(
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
        )

    for step_idx in range(1, env.max_steps + 1):
        t0 = time.perf_counter()
        tau_nom = nominal_fn(env, obs)
        cbf_intv = False
        if safety_filter is not None:
            tau_cmd, sf = safety_filter.filter_torque(env, tau_nom)
            cbf_intv = bool(sf["cbf_intervened"])
            if cbf_intv:
                intv += 1
        else:
            tau_cmd = tau_nom
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        obs, _r, _term, trunc, info = env.step_with_torque(tau_cmd)
        min_clr = min(min_clr, float(info["min_clearance_m"]))
        energy += float(info["step_energy_j"])
        if info["violated"]:
            ever_viol = True
            viol_steps += 1
        if info["reached"]:
            ever_reached = True

        if record_frames:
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
                    "cbf_intervened": cbf_intv,
                }
            )
        if trunc:
            break

    final_dist = float(info["dist_to_target"])
    out: dict[str, Any] = {
        "seed": seed,
        "health_index": health_index,
        "success": bool(final_dist < 0.075 or ever_reached),
        "final_dist_m": final_dist,
        "ever_violated": ever_viol,
        "violation_steps": viol_steps,
        "min_clearance_m": min_clr,
        "energy_j": energy,
        "interventions": intv,
        "steps": len(lat_ms),
        "latencies_ms": lat_ms,
        "target_pos": [round(float(x), 4) for x in info["target_pos"]],
        "safe_radius": SAFE_RADIUS_3D,
    }
    if record_frames:
        out["frames"] = frames
    return out


def _eval_3d(
    name: str,
    label: str,
    nominal_fn: Callable[[FactoryArm3DEnv, np.ndarray], np.ndarray],
    use_cbf: bool,
    eval_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    env = FactoryArm3DEnv(obstacle_enabled=True, moving_obstacle=True)
    cbf = CbfSafetyFilter3D(env.model, use_nominal_model=True) if use_cbf else None
    eps: list[dict[str, Any]] = []
    all_lat: list[float] = []
    for sp in eval_specs:
        ep = rollout_3d_episode(
            env,
            seed=sp["seed"],
            health_index=sp["health_index"],
            obstacle_enabled=True,
            moving_obstacle=True,
            nominal_fn=nominal_fn,
            safety_filter=cbf,
        )
        ep["group"] = sp["group"]
        eps.append(ep)
        all_lat.extend(ep["latencies_ms"])
    n_eps = [e for e in eps if e["group"] == "normal"]
    d_eps = [e for e in eps if e["group"] == "degraded"]
    tot_steps = max(1, sum(e["steps"] for e in eps))
    summary = {
        "controller": name,
        "label": label,
        "use_cbf": use_cbf,
        "episodes": len(eps),
        "success_rate": round(float(np.mean([e["success"] for e in eps])), 4),
        "normal_success_rate": round(float(np.mean([e["success"] for e in n_eps])), 4),
        "degraded_success_rate": round(float(np.mean([e["success"] for e in d_eps])), 4),
        "mean_final_dist_m": round(float(np.mean([e["final_dist_m"] for e in eps])), 4),
        "safety_violation_rate": round(float(np.mean([e["ever_violated"] for e in eps])), 4),
        "total_violation_steps": int(sum(e["violation_steps"] for e in eps)),
        "min_clearance_m": round(float(min(e["min_clearance_m"] for e in eps)), 4),
        "mean_energy_j": round(float(np.mean([e["energy_j"] for e in eps])), 3),
        "cbf_intervention_rate": round(float(sum(e["interventions"] for e in eps) / tot_steps), 4),
        "control_latency_p50_ms": round(float(np.percentile(all_lat, 50)), 4),
        "control_latency_p99_ms": round(float(np.percentile(all_lat, 99)), 4),
    }
    print(
        f"  - {name:10s} | success={summary['success_rate']*100:5.1f}% "
        f"(정상 {summary['normal_success_rate']*100:5.1f}% / 열화 {summary['degraded_success_rate']*100:5.1f}%) | "
        f"위반율={summary['safety_violation_rate']*100:5.1f}% ({summary['total_violation_steps']:3d} step) | "
        f"p99={summary['control_latency_p99_ms']:.3f}ms"
    )
    return summary


def main() -> None:
    t_total = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) PPO 3D
    ppo_best = MODELS_DIR / "ppo3d_best"
    if ppo_best.exists():
        shutil.rmtree(ppo_best)
    ppo_best.mkdir(parents=True, exist_ok=True)

    print(f"[학습 1/2] 3-DOF PPO ({PPO_3D_STEPS:,} timesteps, SubprocVecEnv={N_ENVS})...")
    vec_env = SubprocVecEnv([_make_3d_env(i) for i in range(N_ENVS)])
    ev_env = Monitor(FactoryArm3DEnv(obstacle_enabled=True, moving_obstacle=True, randomize_health=True))
    ev_env.reset(seed=711)
    cb_p = EvalCallback(
        ev_env,
        best_model_save_path=str(ppo_best),
        log_path=str(ppo_best),
        eval_freq=max(1, 16_000 // N_ENVS),
        n_eval_episodes=10,
        deterministic=True,
        verbose=0,
    )
    t0 = time.perf_counter()
    ppo = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=_linear_schedule(3e-4, 3e-5),
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        gamma=0.985,
        ent_coef=0.003,
        policy_kwargs={"net_arch": [256, 256]},
        seed=42,
        verbose=0,
        device="cpu",
    )
    ppo.learn(total_timesteps=PPO_3D_STEPS, callback=cb_p)
    ppo_sec = time.perf_counter() - t0
    vec_env.close()
    ev_env.close()
    if (ppo_best / "best_model.zip").is_file():
        ppo = PPO.load(str(ppo_best / "best_model.zip"), device="cpu")
    ppo.save(str(MODELS_DIR / "ppo_arm3d.zip"))
    print(f"  -> PPO 3D 저장 완료 ({ppo_sec:.1f}초)")

    # 2) SAC 3D
    sac_best = MODELS_DIR / "sac3d_best"
    if sac_best.exists():
        shutil.rmtree(sac_best)
    sac_best.mkdir(parents=True, exist_ok=True)

    print(f"[학습 2/2] 3-DOF SAC ({SAC_3D_STEPS:,} timesteps)...")
    s_tr = Monitor(FactoryArm3DEnv(obstacle_enabled=True, moving_obstacle=True, randomize_health=True))
    s_tr.reset(seed=42)
    s_ev = Monitor(FactoryArm3DEnv(obstacle_enabled=True, moving_obstacle=True, randomize_health=True))
    s_ev.reset(seed=811)
    cb_s = EvalCallback(
        s_ev,
        best_model_save_path=str(sac_best),
        log_path=str(sac_best),
        eval_freq=10_000,
        n_eval_episodes=10,
        deterministic=True,
        verbose=0,
    )
    t0 = time.perf_counter()
    sac = SAC(
        "MlpPolicy",
        s_tr,
        learning_rate=3e-4,
        buffer_size=100_000,
        learning_starts=2000,
        batch_size=256,
        train_freq=4,
        gradient_steps=2,
        tau=0.008,
        gamma=0.985,
        ent_coef="auto",
        policy_kwargs={"net_arch": [256, 256]},
        seed=42,
        verbose=0,
        device="cpu",
    )
    sac.learn(total_timesteps=SAC_3D_STEPS, callback=cb_s)
    sac_sec = time.perf_counter() - t0
    s_tr.close()
    s_ev.close()
    if (sac_best / "best_model.zip").is_file():
        sac = SAC.load(str(sac_best / "best_model.zip"), device="cpu")
    sac.save(str(MODELS_DIR / "sac_arm3d.zip"))
    print(f"  -> SAC 3D 저장 완료 ({sac_sec:.1f}초)")

    # 3) 6종 평가
    pd3d = Pd3DController()
    specs = _make_eval_specs()
    pd_fn = lambda env, _obs: pd3d.act_torque(env)
    ppo_fn = lambda env, obs: np.asarray(ppo.predict(obs, deterministic=True)[0], dtype=np.float64) * env.tau_max
    sac_fn = lambda env, obs: np.asarray(sac.predict(obs, deterministic=True)[0], dtype=np.float64) * env.tau_max

    print("\n[평가] 3-DOF 이동 장애물 고정 시드 30개 (정상 15 + 열화 15)")
    controllers = [
        _eval_3d("pd3d_raw", "3D 작업공간 PD (필터 없음)", pd_fn, False, specs),
        _eval_3d("pd3d_cbf", "3D 작업공간 PD + 시간가변 HOCBF", pd_fn, True, specs),
        _eval_3d("ppo3d_raw", "3D PPO (필터 없음)", ppo_fn, False, specs),
        _eval_3d("ppo3d_cbf", "3D PPO + 시간가변 HOCBF", ppo_fn, True, specs),
        _eval_3d("sac3d_raw", "3D SAC (필터 없음)", sac_fn, False, specs),
        _eval_3d("sac3d_cbf", "3D SAC + 시간가변 HOCBF", sac_fn, True, specs),
    ]
    safe = [c for c in controllers if c["safety_violation_rate"] <= 0.05]
    pool = safe if safe else controllers
    winner = max(pool, key=lambda c: (c["success_rate"], -c["safety_violation_rate"], -c["mean_energy_j"]))

    report = {
        "environment": {
            "engine": "MuJoCo 4.2.0 3-DOF (RK4, dt_sim=2ms, dt_ctrl=10ms)",
            "links_m": [0.42, 0.38],
            "obstacle_radius_m": 0.11,
            "safe_radius_m": SAFE_RADIUS_3D,
            "floor_z_min_m": FLOOR_Z_MIN,
            "moving_obstacle": True,
            "eval_episodes": len(specs),
        },
        "training": {
            "ppo3d_timesteps": PPO_3D_STEPS,
            "sac3d_timesteps": SAC_3D_STEPS,
            "ppo3d_train_sec": round(ppo_sec, 2),
            "sac3d_train_sec": round(sac_sec, 2),
        },
        "selection_rule": "안전 위반율 5% 이하 후보 중 도달 성공률 최대",
        "selected_controller": winner["controller"],
        "controllers": controllers,
        "total_time_sec": round(time.perf_counter() - t_total, 2),
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    fn_map = {
        "pd3d_raw": pd_fn, "pd3d_cbf": pd_fn,
        "ppo3d_raw": ppo_fn, "ppo3d_cbf": ppo_fn,
        "sac3d_raw": sac_fn, "sac3d_cbf": sac_fn,
    }
    s_env = FactoryArm3DEnv(obstacle_enabled=True, moving_obstacle=True)
    sample_ep = rollout_3d_episode(
        s_env,
        seed=3003,
        health_index=1.0,
        obstacle_enabled=True,
        moving_obstacle=True,
        nominal_fn=fn_map[winner["controller"]],
        safety_filter=CbfSafetyFilter3D(s_env.model, use_nominal_model=True) if winner["use_cbf"] else None,
        record_frames=True,
    )
    sample_ep["controller"] = winner["controller"]
    sample_ep.pop("latencies_ms", None)
    SAMPLE_EP_PATH.write_text(json.dumps(sample_ep, ensure_ascii=False), encoding="utf-8")
    print(f"\n[완료] 3D 선정 제어기: {winner['controller']} | 결과 저장: {ARTIFACT_PATH} ({report['total_time_sec']}초)")


if __name__ == "__main__":
    main()
