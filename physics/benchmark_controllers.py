"""MuJoCo 로봇팔 제어기 6종 비교 학습·평가 스크립트 (PD, PPO, SAC × Raw / HOCBF 안전 필터).

개선 사항:
- PPO: SubprocVecEnv(4) 병렬 환경, 400,000 timesteps, 선형 LR 감쇠(3e-4 -> 3e-5), [256, 256], EvalCallback
- SAC: 120,000 timesteps, replay buffer 120,000, [256, 256], train_freq=4 / gradient_steps=2, EvalCallback
- 대시보드 샘플 에피소드: 최종 선정 제어기(selected_controller) 기준으로 자동 생성

실행 예시:
    .venv/bin/python -m physics.benchmark_controllers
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

from physics.env import FactoryArmEnv, SAFE_RADIUS
from physics.safety_filter import CbfSafetyFilter, PdTaskSpaceController

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase3_physical_ai_benchmark.json"
SAMPLE_EP_PATH = ROOT_DIR / "docs" / "artifacts" / "phase3_sample_episode.json"

PPO_TIMESTEPS = 400_000
SAC_TIMESTEPS = 120_000
PPO_N_ENVS = 4


def _linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    """SB3 progress_remaining(1.0 -> 0.0)에 따른 선형 학습률 스케줄."""

    def _fn(progress_remaining: float) -> float:
        return float(final_value + (initial_value - final_value) * progress_remaining)

    return _fn


def _make_train_env(seed_offset: int) -> Callable[[], Monitor]:
    """SubprocVecEnv 워커용 pickle 가능 학습 환경 팩토리."""

    def _init() -> Monitor:
        env = FactoryArmEnv(obstacle_enabled=True, randomize_health=True, scenario_mode="crossing")
        env.reset(seed=42 + seed_offset * 1000)
        return Monitor(env)

    return _init


def _make_eval_specs() -> list[dict[str, Any]]:
    """정상 설비(health=1.0) 15개 + 열화 설비(health=0.45) 15개 고정 시드 평가 조건."""
    specs: list[dict[str, Any]] = []
    for i in range(15):
        specs.append({"seed": 1000 + i, "health_index": 1.0, "group": "normal"})
    for i in range(15):
        specs.append({"seed": 2000 + i, "health_index": 0.45, "group": "degraded"})
    return specs


def rollout_episode(
    env: FactoryArmEnv,
    *,
    seed: int,
    health_index: float,
    obstacle_enabled: bool,
    nominal_torque_fn: Callable[[FactoryArmEnv, np.ndarray], np.ndarray],
    safety_filter: CbfSafetyFilter | None = None,
    record_frames: bool = False,
) -> dict[str, Any]:
    obs, info = env.reset(
        seed=seed,
        options={"health_index": health_index, "obstacle_enabled": obstacle_enabled},
    )
    ever_violated = False
    violation_steps = 0
    min_clearance = float(info["min_clearance_m"])
    total_energy = 0.0
    interventions = 0
    latencies_ms: list[float] = []
    ever_reached = False
    frames: list[dict[str, Any]] = []

    if record_frames:
        frames.append(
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
        )

    for step_idx in range(1, env.max_steps + 1):
        t0 = time.perf_counter()
        tau_nom = nominal_torque_fn(env, obs)
        cbf_intervened = False
        if safety_filter is not None:
            tau_cmd, sf_info = safety_filter.filter_torque(env, tau_nom)
            cbf_intervened = bool(sf_info["cbf_intervened"])
            if cbf_intervened:
                interventions += 1
        else:
            tau_cmd = tau_nom
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        obs, _rew, _term, trunc, info = env.step_with_torque(tau_cmd)
        min_clearance = min(min_clearance, float(info["min_clearance_m"]))
        total_energy += float(info["step_energy_j"])
        if info["violated"]:
            ever_violated = True
            violation_steps += 1
        if info["reached"]:
            ever_reached = True

        if record_frames:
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

    final_dist = float(info["dist_to_target"])
    success = bool(final_dist < 0.06 or ever_reached)
    result: dict[str, Any] = {
        "seed": seed,
        "health_index": health_index,
        "success": success,
        "final_dist_m": final_dist,
        "ever_violated": ever_violated,
        "violation_steps": violation_steps,
        "min_clearance_m": min_clearance,
        "energy_j": total_energy,
        "interventions": interventions,
        "steps": len(latencies_ms),
        "latencies_ms": latencies_ms,
        "target_pos": [round(float(x), 4) for x in info["target_pos"]],
        "obstacle_pos": [round(float(x), 4) for x in info["obstacle_pos"]],
        "safe_radius": SAFE_RADIUS,
    }
    if record_frames:
        result["frames"] = frames
    return result


def evaluate_controller(
    name: str,
    label: str,
    nominal_fn: Callable[[FactoryArmEnv, np.ndarray], np.ndarray],
    use_cbf: bool,
    eval_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    env = FactoryArmEnv(obstacle_enabled=True, scenario_mode="crossing")
    cbf = CbfSafetyFilter(env.model) if use_cbf else None

    episodes: list[dict[str, Any]] = []
    all_lat: list[float] = []
    for sp in eval_specs:
        ep = rollout_episode(
            env,
            seed=sp["seed"],
            health_index=sp["health_index"],
            obstacle_enabled=True,
            nominal_torque_fn=nominal_fn,
            safety_filter=cbf,
        )
        ep["group"] = sp["group"]
        episodes.append(ep)
        all_lat.extend(ep["latencies_ms"])

    normal_eps = [e for e in episodes if e["group"] == "normal"]
    degraded_eps = [e for e in episodes if e["group"] == "degraded"]
    total_steps = max(1, sum(e["steps"] for e in episodes))
    lat_arr = np.asarray(all_lat, dtype=np.float64)

    summary = {
        "controller": name,
        "label": label,
        "use_cbf": use_cbf,
        "episodes": len(episodes),
        "success_rate": round(float(np.mean([e["success"] for e in episodes])), 4),
        "normal_success_rate": round(float(np.mean([e["success"] for e in normal_eps])), 4),
        "degraded_success_rate": round(float(np.mean([e["success"] for e in degraded_eps])), 4),
        "mean_final_dist_m": round(float(np.mean([e["final_dist_m"] for e in episodes])), 4),
        "safety_violation_rate": round(float(np.mean([e["ever_violated"] for e in episodes])), 4),
        "total_violation_steps": int(sum(e["violation_steps"] for e in episodes)),
        "min_clearance_m": round(float(min(e["min_clearance_m"] for e in episodes)), 4),
        "mean_energy_j": round(float(np.mean([e["energy_j"] for e in episodes])), 3),
        "cbf_intervention_rate": round(float(sum(e["interventions"] for e in episodes) / total_steps), 4),
        "control_latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "control_latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
    }
    print(
        f"  - {name:10s} | success={summary['success_rate']*100:5.1f}% "
        f"(정상 {summary['normal_success_rate']*100:5.1f}% / 열화 {summary['degraded_success_rate']*100:5.1f}%) | "
        f"위반율={summary['safety_violation_rate']*100:5.1f}% ({summary['total_violation_steps']:3d} step) | "
        f"p99={summary['control_latency_p99_ms']:.3f}ms"
    )
    return summary


def train_policies() -> tuple[PPO, SAC, dict[str, Any]]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) PPO (SubprocVecEnv 4개 병렬, 400k timesteps, EvalCallback 최적 체크포인트 선택)
    ppo_best_dir = MODELS_DIR / "ppo_best"
    if ppo_best_dir.exists():
        shutil.rmtree(ppo_best_dir)
    ppo_best_dir.mkdir(parents=True, exist_ok=True)

    ppo_vec_env = SubprocVecEnv([_make_train_env(i) for i in range(PPO_N_ENVS)])
    ppo_eval_env = Monitor(FactoryArmEnv(obstacle_enabled=True, randomize_health=True, scenario_mode="crossing"))
    ppo_eval_env.reset(seed=777)
    ppo_eval_cb = EvalCallback(
        ppo_eval_env,
        best_model_save_path=str(ppo_best_dir),
        log_path=str(ppo_best_dir),
        eval_freq=max(1, 16_000 // PPO_N_ENVS),
        n_eval_episodes=10,
        deterministic=True,
        render=False,
        verbose=0,
    )

    print(f"[학습 1/2] PPO 정책 학습 ({PPO_TIMESTEPS:,} timesteps, SubprocVecEnv={PPO_N_ENVS})...")
    t0 = time.perf_counter()
    ppo = PPO(
        "MlpPolicy",
        ppo_vec_env,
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
    ppo.learn(total_timesteps=PPO_TIMESTEPS, callback=ppo_eval_cb)
    ppo_sec = time.perf_counter() - t0
    ppo_vec_env.close()
    ppo_eval_env.close()

    ppo_best_zip = ppo_best_dir / "best_model.zip"
    if ppo_best_zip.is_file():
        ppo = PPO.load(str(ppo_best_zip), device="cpu")
        ppo_best_source = "eval_callback_best"
    else:
        ppo_best_source = "final"
    ppo.save(str(MODELS_DIR / "ppo_factory_arm.zip"))
    print(f"  -> PPO 저장 완료 ({ppo_sec:.1f}초, source={ppo_best_source})")

    # 2) SAC (120k timesteps, EvalCallback 최적 체크포인트 선택)
    sac_best_dir = MODELS_DIR / "sac_best"
    if sac_best_dir.exists():
        shutil.rmtree(sac_best_dir)
    sac_best_dir.mkdir(parents=True, exist_ok=True)

    sac_train_env = Monitor(FactoryArmEnv(obstacle_enabled=True, randomize_health=True, scenario_mode="crossing"))
    sac_train_env.reset(seed=42)
    sac_eval_env = Monitor(FactoryArmEnv(obstacle_enabled=True, randomize_health=True, scenario_mode="crossing"))
    sac_eval_env.reset(seed=888)
    sac_eval_cb = EvalCallback(
        sac_eval_env,
        best_model_save_path=str(sac_best_dir),
        log_path=str(sac_best_dir),
        eval_freq=10_000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
        verbose=0,
    )

    print(f"[학습 2/2] SAC 정책 학습 ({SAC_TIMESTEPS:,} timesteps)...")
    t0 = time.perf_counter()
    sac = SAC(
        "MlpPolicy",
        sac_train_env,
        learning_rate=3e-4,
        buffer_size=120_000,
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
    sac.learn(total_timesteps=SAC_TIMESTEPS, callback=sac_eval_cb)
    sac_sec = time.perf_counter() - t0
    sac_train_env.close()
    sac_eval_env.close()

    sac_best_zip = sac_best_dir / "best_model.zip"
    if sac_best_zip.is_file():
        sac = SAC.load(str(sac_best_zip), device="cpu")
        sac_best_source = "eval_callback_best"
    else:
        sac_best_source = "final"
    sac.save(str(MODELS_DIR / "sac_factory_arm.zip"))
    print(f"  -> SAC 저장 완료 ({sac_sec:.1f}초, source={sac_best_source})")

    return ppo, sac, {
        "ppo_train_sec": round(ppo_sec, 2),
        "sac_train_sec": round(sac_sec, 2),
        "ppo_best_source": ppo_best_source,
        "sac_best_source": sac_best_source,
    }


def main() -> None:
    t_total = time.perf_counter()
    ppo, sac, train_meta = train_policies()
    pd_ctrl = PdTaskSpaceController()
    eval_specs = _make_eval_specs()

    def pd_fn(env: FactoryArmEnv, _obs: np.ndarray) -> np.ndarray:
        return pd_ctrl.act_torque(env)

    def ppo_fn(env: FactoryArmEnv, obs: np.ndarray) -> np.ndarray:
        act, _ = ppo.predict(obs, deterministic=True)
        return np.asarray(act, dtype=np.float64) * env.tau_max

    def sac_fn(env: FactoryArmEnv, obs: np.ndarray) -> np.ndarray:
        act, _ = sac.predict(obs, deterministic=True)
        return np.asarray(act, dtype=np.float64) * env.tau_max

    print("\n[평가] 고정 시드 30개 에피소드 (정상 15 + 열화 health=0.45 15)")
    controllers = [
        evaluate_controller("pd_ik_raw", "작업공간 PD (안전 필터 없음)", pd_fn, False, eval_specs),
        evaluate_controller("pd_ik_cbf", "작업공간 PD + HOCBF 필터", pd_fn, True, eval_specs),
        evaluate_controller("ppo_raw", "PPO (안전 필터 없음)", ppo_fn, False, eval_specs),
        evaluate_controller("ppo_cbf", "PPO + HOCBF 필터", ppo_fn, True, eval_specs),
        evaluate_controller("sac_raw", "SAC (안전 필터 없음)", sac_fn, False, eval_specs),
        evaluate_controller("sac_cbf", "SAC + HOCBF 필터", sac_fn, True, eval_specs),
    ]

    # 안전 위반 최소 -> 성공률 최대 기준 선정
    safe_candidates = [c for c in controllers if c["safety_violation_rate"] <= 0.05]
    pool = safe_candidates if safe_candidates else controllers
    winner = max(pool, key=lambda c: (c["success_rate"], -c["safety_violation_rate"], -c["mean_energy_j"]))

    report = {
        "environment": {
            "engine": "MuJoCo 4.2.0 (RK4, dt_sim=2ms, dt_ctrl=10ms)",
            "links_m": [0.45, 0.40],
            "obstacle_radius_m": 0.10,
            "safety_margin_m": 0.04,
            "safe_radius_m": SAFE_RADIUS,
            "eval_episodes": len(eval_specs),
            "normal_health": 1.0,
            "degraded_health": 0.45,
        },
        "training": {
            "ppo_timesteps": PPO_TIMESTEPS,
            "sac_timesteps": SAC_TIMESTEPS,
            "ppo_n_envs": PPO_N_ENVS,
            "policy_net_arch": [256, 256],
            **train_meta,
        },
        "selection_rule": "안전 위반율 5% 이하 후보 중 도달 성공률 최대",
        "selected_controller": winner["controller"],
        "controllers": controllers,
        "total_time_sec": round(time.perf_counter() - t_total, 2),
    }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 대시보드 초기 미리보기용 샘플 에피소드 저장 (선정 제어기 기준)
    fn_map = {
        "pd_ik_raw": pd_fn,
        "pd_ik_cbf": pd_fn,
        "ppo_raw": ppo_fn,
        "ppo_cbf": ppo_fn,
        "sac_raw": sac_fn,
        "sac_cbf": sac_fn,
    }
    sample_ctrl = winner["controller"]
    sample_env = FactoryArmEnv(obstacle_enabled=True, scenario_mode="crossing")
    sample_ep = rollout_episode(
        sample_env,
        seed=1003,
        health_index=1.0,
        obstacle_enabled=True,
        nominal_torque_fn=fn_map[sample_ctrl],
        safety_filter=CbfSafetyFilter(sample_env.model) if winner["use_cbf"] else None,
        record_frames=True,
    )
    sample_ep["controller"] = sample_ctrl
    sample_ep.pop("latencies_ms", None)
    SAMPLE_EP_PATH.write_text(json.dumps(sample_ep, ensure_ascii=False), encoding="utf-8")

    print(f"\n[완료] 선정 제어기: {winner['controller']} | 결과 저장: {ARTIFACT_PATH} ({report['total_time_sec']}초)")


if __name__ == "__main__":
    main()
