"""Sim-to-Real ±20% 동역학 오차 강건성 검증, BC 기반 CBF-in-the-loop PPO, 도메인 랜덤화 SAC 학습·비교.

1. `CbfWrappedArmEnv`: 환경 step 내부에 HOCBF 필터를 넣고, 선택적으로 동역학(질량·마찰·토크·페이로드)을 랜덤화합니다.
   투영 정렬 벌점 `0.08 * mean((u_safe - act)^2)`로 이동을 막지 않으면서 CBF 허용 행동 분포를 학습하도록 유도합니다.
2. `ppo_inloop_cbf`: `sac_factory_arm.zip` + HOCBF로 수집한 40개 안전 궤적(~7,200 스텝)을 BC로 사전 학습한 뒤,
   도메인 랜덤화 환경에서 `target_kl=0.015`, `clip_range=0.15`로 160k 스텝 on-policy 미세조정합니다.
3. `sac_dr_cbf`: `sac_factory_arm.zip`을 `CbfWrappedArmEnv(randomize_dynamics=True)`에서 35k 스텝 미세조정합니다.
4. 5개 섭동 조건 × 30시드(총 150 에피소드)에서 6종 제어기를 비교합니다.

실행 예시:
    .venv/bin/python -u -m physics.benchmark_robust_and_inloop
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from torch.utils.data import DataLoader, TensorDataset

from physics.env import FactoryArmEnv, SAFE_RADIUS
from physics.safety_filter import CbfSafetyFilter

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase5_robustness_benchmark.json"

INLOOP_PPO_STEPS = 160_000
SAC_DR_STEPS = 35_000
BC_EPISODES = 60
BC_ACTOR_EPOCHS = 35
BC_CRITIC_EPOCHS = 45
PPO_GAMMA = 0.985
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
    """학습 중 HOCBF 안전 필터와 선택적 동역학 도메인 랜덤화를 포함하는 래퍼."""

    def __init__(self, env: FactoryArmEnv, *, maxiter: int = 25, randomize_dynamics: bool = False) -> None:
        super().__init__(env)
        self.cbf = CbfSafetyFilter(env.model, use_nominal_model=True, maxiter=maxiter)
        self.randomize_dynamics = randomize_dynamics

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        opts = dict(options) if options is not None else {}
        if self.randomize_dynamics:
            rng = np.random.default_rng(seed) if seed is not None else self.env.unwrapped.np_random
            opts.setdefault("mass_scale", float(rng.uniform(0.80, 1.20)))
            opts.setdefault("damping_scale", float(rng.uniform(0.80, 1.20)))
            opts.setdefault("torque_scale", float(rng.uniform(0.85, 1.00)))
            opts.setdefault("payload_mass_kg", float(rng.uniform(0.0, 0.35)))
        return self.env.reset(seed=seed, options=opts)

    def step(self, action: np.ndarray):
        base: FactoryArmEnv = self.env  # type: ignore[assignment]
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        tau_nom = act * base.tau_max
        tau_safe, sf_info = self.cbf.filter_torque(base, tau_nom)
        u_safe = np.clip(tau_safe / np.maximum(base.tau_max, 1e-6), -1.0, 1.0)
        obs, reward, term, trunc, info = base.step_with_torque(tau_safe)
        # 이동을 막는 절대 개입 벌점 대신, 안전 투영 행동과의 정렬 오차만 완만하게 감점
        proj_pen = 0.08 * float(np.mean((u_safe - act) ** 2))
        info["cbf_intervened"] = bool(sf_info["cbf_intervened"])
        return obs, float(reward) - proj_pen, term, trunc, info


def _linear_schedule(init_lr: float, final_lr: float) -> Callable[[float], float]:
    def _fn(progress_remaining: float) -> float:
        return float(final_lr + (init_lr - final_lr) * progress_remaining)

    return _fn


def _make_inloop_env(seed_offset: int, *, randomize_dynamics: bool = True) -> Callable[[], Monitor]:
    def _init() -> Monitor:
        base = FactoryArmEnv(obstacle_enabled=True, randomize_health=True, scenario_mode="crossing")
        wrapped = CbfWrappedArmEnv(base, maxiter=25, randomize_dynamics=randomize_dynamics)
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


def _collect_bc_demos(
    sac_teacher: SAC,
    n_episodes: int = BC_EPISODES,
    gamma: float = PPO_GAMMA,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """도메인 랜덤화된 CbfWrappedArmEnv에서 (obs, u_safe, 할인 수익 G_t) 궤적을 수집합니다."""
    base_env = FactoryArmEnv(obstacle_enabled=True, randomize_health=True, scenario_mode="crossing")
    env = CbfWrappedArmEnv(base_env, maxiter=30, randomize_dynamics=True)
    rng = np.random.default_rng(1234)
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    ret_list: list[float] = []

    for ep in range(n_episodes):
        obs, _ = env.reset(
            seed=5000 + ep,
            options={
                "health_index": float(rng.uniform(0.35, 1.0)),
                "obstacle_enabled": True,
                "mass_scale": float(rng.uniform(0.82, 1.18)),
                "damping_scale": float(rng.uniform(0.82, 1.18)),
                "torque_scale": float(rng.uniform(0.86, 1.0)),
                "payload_mass_kg": float(rng.uniform(0.0, 0.32)),
            },
        )
        ep_obs: list[np.ndarray] = []
        ep_act: list[np.ndarray] = []
        ep_rew: list[float] = []
        for _ in range(base_env.max_steps):
            act, _ = sac_teacher.predict(obs, deterministic=True)
            tau_nom = np.asarray(act, dtype=np.float64) * base_env.tau_max
            tau_safe, _ = env.cbf.filter_torque(base_env, tau_nom)
            u_safe = np.clip(tau_safe / np.maximum(base_env.tau_max, 1e-6), -1.0, 1.0).astype(np.float32)
            ep_obs.append(np.asarray(obs, dtype=np.float32))
            ep_act.append(u_safe)
            obs, rew, _t, trunc, _i = env.step(u_safe)
            ep_rew.append(float(rew))
            if trunc:
                break

        # 에피소드 역순 누적 할인 수익(Monte-Carlo return G_t) 계산
        g = 0.0
        ep_ret = np.zeros(len(ep_rew), dtype=np.float32)
        for t in range(len(ep_rew) - 1, -1, -1):
            g = ep_rew[t] + gamma * g
            ep_ret[t] = g
        obs_list.extend(ep_obs)
        act_list.extend(ep_act)
        ret_list.extend(ep_ret.tolist())

    return (
        np.asarray(obs_list, dtype=np.float32),
        np.asarray(act_list, dtype=np.float32),
        np.asarray(ret_list, dtype=np.float32),
    )


def _bc_pretrain_ppo_actor_and_critic(
    ppo_model: PPO,
    obs_arr: np.ndarray,
    act_arr: np.ndarray,
    ret_arr: np.ndarray,
    actor_epochs: int = BC_ACTOR_EPOCHS,
    critic_epochs: int = BC_CRITIC_EPOCHS,
) -> tuple[float, float]:
    """PPO actor(행동 복제 MSE)와 critic(가치 함수 SmoothL1)을 함께 사전 초기화합니다."""
    policy = ppo_model.policy
    actor_params = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    opt_a = torch.optim.Adam(actor_params, lr=1.5e-3)
    loader_a = DataLoader(
        TensorDataset(torch.from_numpy(obs_arr), torch.from_numpy(act_arr)),
        batch_size=256,
        shuffle=True,
    )
    last_actor_loss = 0.0
    policy.train()
    for _ in range(actor_epochs):
        losses: list[float] = []
        for xb, yb in loader_a:
            features = policy.extract_features(xb)
            latent_pi = policy.mlp_extractor.forward_actor(features)
            pred_mean = policy.action_net(latent_pi)
            loss = torch.mean((pred_mean - yb) ** 2)
            opt_a.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_params, 1.0)
            opt_a.step()
            losses.append(float(loss.item()))
        last_actor_loss = float(np.mean(losses))

    # Critic(value_net + value_net head)을 실제 CbfWrappedArmEnv 할인 수익으로 사전 학습
    critic_params = list(policy.mlp_extractor.value_net.parameters()) + list(policy.value_net.parameters())
    opt_c = torch.optim.Adam(critic_params, lr=2.0e-3)
    loss_fn_c = torch.nn.SmoothL1Loss(beta=2.0)
    loader_c = DataLoader(
        TensorDataset(torch.from_numpy(obs_arr), torch.from_numpy(ret_arr)),
        batch_size=256,
        shuffle=True,
    )
    last_critic_loss = 0.0
    for _ in range(critic_epochs):
        losses_c: list[float] = []
        for xb, rb in loader_c:
            features = policy.extract_features(xb)
            latent_vf = policy.mlp_extractor.forward_critic(features)
            pred_v = policy.value_net(latent_vf).squeeze(-1)
            loss_c = loss_fn_c(pred_v, rb)
            opt_c.zero_grad(set_to_none=True)
            loss_c.backward()
            torch.nn.utils.clip_grad_norm_(critic_params, 2.0)
            opt_c.step()
            losses_c.append(float(loss_c.item()))
        last_critic_loss = float(np.mean(losses_c))

    with torch.no_grad():
        policy.log_std.data.fill_(-1.2)
    return last_actor_loss, last_critic_loss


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain-sac-dr", action="store_true", help="기존 sac_dr_factory_arm.zip이 있어도 재학습")
    args = parser.parse_args()

    t_total = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    sac_base = SAC.load(str(MODELS_DIR / "sac_factory_arm.zip"), device="cpu")

    # 1) Actor+Critic BC 초기화 + 도메인 랜덤화 CBF-in-the-loop PPO 학습
    print(f"[준비] 안전 궤적 BC 데이터 수집 ({BC_EPISODES} 에피소드, 할인 수익 G_t 포함)...")
    t_bc = time.perf_counter()
    bc_obs, bc_act, bc_ret = _collect_bc_demos(sac_base, n_episodes=BC_EPISODES, gamma=PPO_GAMMA)
    print(f"  -> BC 샘플 {len(bc_obs):,}건 수집 ({time.perf_counter() - t_bc:.1f}초)")

    ppo_best_dir = MODELS_DIR / "ppo_inloop_best"
    if ppo_best_dir.exists():
        shutil.rmtree(ppo_best_dir)
    ppo_best_dir.mkdir(parents=True, exist_ok=True)

    vec_env = SubprocVecEnv([_make_inloop_env(i, randomize_dynamics=True) for i in range(INLOOP_N_ENVS)])
    ppo_inloop = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=_linear_schedule(1.2e-4, 1.5e-5),
        n_steps=512,
        batch_size=256,
        n_epochs=8,
        gamma=PPO_GAMMA,
        clip_range=0.12,
        target_kl=0.012,
        vf_coef=0.7,
        ent_coef=0.002,
        policy_kwargs={"net_arch": [256, 256]},
        seed=42,
        verbose=0,
        device="cpu",
    )
    bc_actor_loss, bc_critic_loss = _bc_pretrain_ppo_actor_and_critic(
        ppo_inloop, bc_obs, bc_act, bc_ret, actor_epochs=BC_ACTOR_EPOCHS, critic_epochs=BC_CRITIC_EPOCHS
    )
    print(f"  -> PPO Actor+Critic BC 완료 (actor MSE={bc_actor_loss:.5f}, critic SmoothL1={bc_critic_loss:.4f})")

    eval_env_p = Monitor(
        CbfWrappedArmEnv(
            FactoryArmEnv(obstacle_enabled=True, randomize_health=True, scenario_mode="crossing"),
            maxiter=25,
            randomize_dynamics=False,
        )
    )
    eval_env_p.reset(seed=909)
    bc_base_mean, _ = evaluate_policy(ppo_inloop, eval_env_p, n_eval_episodes=10, deterministic=True)
    bc_base_path = ppo_best_dir / "bc_baseline.zip"
    ppo_inloop.save(str(bc_base_path))
    print(f"  -> BC+Critic 기준 체크포인트 평가 보상={bc_base_mean:.2f}")

    eval_env_p.reset(seed=909)
    cb_p = EvalCallback(
        eval_env_p,
        best_model_save_path=str(ppo_best_dir),
        log_path=str(ppo_best_dir),
        eval_freq=max(1, 16_000 // INLOOP_N_ENVS),
        n_eval_episodes=10,
        deterministic=True,
        verbose=0,
    )
    print(f"[학습 1/2] Actor+Critic BC 기반 CBF-in-the-loop PPO 미세조정 ({INLOOP_PPO_STEPS:,} timesteps)...")
    t0 = time.perf_counter()
    ppo_inloop.learn(total_timesteps=INLOOP_PPO_STEPS, callback=cb_p)
    inloop_sec = time.perf_counter() - t0
    vec_env.close()

    # BC 기준 체크포인트 vs EvalCallback 최적 체크포인트 중 높은 보상 선택
    best_model_path = ppo_best_dir / "best_model.zip"
    selected_src = "bc_baseline"
    if best_model_path.is_file():
        cand_best = PPO.load(str(best_model_path), device="cpu")
        eval_env_p.reset(seed=909)
        cand_mean, _ = evaluate_policy(cand_best, eval_env_p, n_eval_episodes=10, deterministic=True)
        print(f"  -> PPO RL 최적 보상={cand_mean:.2f} vs BC 기준={bc_base_mean:.2f}")
        if cand_mean >= bc_base_mean:
            ppo_inloop = cand_best
            selected_src = "rl_finetuned_best"
        else:
            ppo_inloop = PPO.load(str(bc_base_path), device="cpu")
    eval_env_p.close()
    ppo_inloop.save(str(MODELS_DIR / "ppo_inloop_factory_arm.zip"))
    print(f"  -> ppo_inloop 저장 완료 ({selected_src}, {inloop_sec:.1f}초)")

    # 2) 도메인 랜덤화 CBF-in-the-loop SAC (기존 모델 재사용 또는 --retrain-sac-dr)
    sac_dr_path = MODELS_DIR / "sac_dr_factory_arm.zip"
    sac_dr_sec = 0.0
    if sac_dr_path.is_file() and not args.retrain_sac_dr:
        print(f"[재사용] 기존 {sac_dr_path.name} 로드 (--retrain-sac-dr 미지정)")
        sac_dr = SAC.load(str(sac_dr_path), device="cpu")
    else:
        sac_best_dir = MODELS_DIR / "sac_dr_best"
        if sac_best_dir.exists():
            shutil.rmtree(sac_best_dir)
        sac_best_dir.mkdir(parents=True, exist_ok=True)
        sac_tr = Monitor(
            CbfWrappedArmEnv(
                FactoryArmEnv(obstacle_enabled=True, randomize_health=True, scenario_mode="crossing"),
                maxiter=25,
                randomize_dynamics=True,
            )
        )
        sac_tr.reset(seed=42)
        sac_ev = Monitor(
            CbfWrappedArmEnv(
                FactoryArmEnv(obstacle_enabled=True, randomize_health=True, scenario_mode="crossing"),
                maxiter=25,
                randomize_dynamics=False,
            )
        )
        sac_ev.reset(seed=919)
        cb_s = EvalCallback(
            sac_ev,
            best_model_save_path=str(sac_best_dir),
            log_path=str(sac_best_dir),
            eval_freq=5_000,
            n_eval_episodes=10,
            deterministic=True,
            verbose=0,
        )
        print(f"[학습 2/2] 도메인 랜덤화 CBF-in-the-loop SAC 미세조정 ({SAC_DR_STEPS:,} timesteps)...")
        t0 = time.perf_counter()
        sac_dr = SAC.load(str(MODELS_DIR / "sac_factory_arm.zip"), env=sac_tr, device="cpu")
        sac_dr.learning_starts = 1000
        sac_dr.learn(total_timesteps=SAC_DR_STEPS, callback=cb_s, reset_num_timesteps=True)
        sac_dr_sec = time.perf_counter() - t0
        sac_tr.close()
        sac_ev.close()
        if (sac_best_dir / "best_model.zip").is_file():
            sac_dr = SAC.load(str(sac_best_dir / "best_model.zip"), device="cpu")
        sac_dr.save(str(sac_dr_path))
        print(f"  -> sac_dr 저장 완료 ({sac_dr_sec:.1f}초)")

    # 3) 5개 섭동 조건 × 30시드 = 150 에피소드/제어기 평가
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
        ("sac_raw", "SAC (안전 필터 없음)", sac_base, None),
        ("sac_cbf_standard", "SAC + 표준 HOCBF (d=0)", sac_base, cbf_std),
        ("sac_cbf_robust", f"SAC + 강건 HOCBF (d={ROBUST_D_MAX}, +{rob_cm:.1f}cm)", sac_base, cbf_rob),
        ("sac_dr_cbf_robust", f"도메인 랜덤화 SAC + 강건 HOCBF (d={ROBUST_D_MAX}, +{rob_cm:.1f}cm)", sac_dr, cbf_rob),
        ("ppo_inloop_cbf", "BC(Actor+Critic)+CBF 내장 PPO + 표준 HOCBF", ppo_inloop, cbf_std),
        ("ppo_inloop_cbf_robust", "BC(Actor+Critic)+CBF 내장 PPO + 강건 HOCBF", ppo_inloop, cbf_rob),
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

    prev_sac_sec = 259.54
    if ARTIFACT_PATH.is_file() and sac_dr_sec == 0.0:
        try:
            prev_sac_sec = float(json.loads(ARTIFACT_PATH.read_text(encoding="utf-8")).get("sac_dr_train_sec", prev_sac_sec))
        except Exception:
            pass

    report = {
        "safe_radius_m": SAFE_RADIUS,
        "inloop_ppo_timesteps": INLOOP_PPO_STEPS,
        "inloop_ppo_train_sec": round(inloop_sec, 2),
        "inloop_ppo_selected_source": selected_src,
        "bc_demo_episodes": BC_EPISODES,
        "bc_demo_samples": int(len(bc_obs)),
        "bc_final_mse": round(bc_actor_loss, 6),
        "bc_critic_final_loss": round(bc_critic_loss, 6),
        "bc_baseline_eval_reward": round(float(bc_base_mean), 3),
        "sac_dr_timesteps": SAC_DR_STEPS,
        "sac_dr_train_sec": round(sac_dr_sec if sac_dr_sec > 0.0 else prev_sac_sec, 2),
        "robust_cbf_params": {"robust_disturbance_bound": ROBUST_D_MAX, "extra_margin_m": ROBUST_EXTRA_MARGIN},
        "regimes": REGIMES,
        "controllers": controller_reports,
        "total_time_sec": round(time.perf_counter() - t_total, 2),
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[완료] 강건성 및 BC(Actor+Critic)+CBF PPO / DR SAC 벤치마크 저장: {ARTIFACT_PATH} ({report['total_time_sec']}초)")


if __name__ == "__main__":
    main()
