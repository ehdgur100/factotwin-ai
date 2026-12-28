"""3-DOF 공간 로봇팔 + 이동 장애물 Sim-to-Real ±20% 동역학 섭동 강건성 평가 스크립트.

기존 `docs/artifacts/phase5_3d_moving_benchmark.json`의 명목 6종 결과를 보존한 채,
4개 섭동 조건 × 30시드 = 120 에피소드에 대한 `robustness_3d` 섹션을 추가/갱신합니다.

실행 예시:
    .venv/bin/python -u -m physics.eval_3d_robustness --d-max 1.2 --extra-margin 0.018
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import SAC

from physics.benchmark_3d import _make_eval_specs
from physics.env_3d import FactoryArm3DEnv
from physics.safety_filter_3d import CbfSafetyFilter3D

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase5_3d_moving_benchmark.json"

REGIMES_3D: list[dict[str, Any]] = [
    {"name": "nominal", "label": "명목 (오차 없음)", "mass_scale": 1.0, "damping_scale": 1.0},
    {"name": "heavy_high_friction", "label": "질량+20% · 마찰+20%", "mass_scale": 1.20, "damping_scale": 1.20},
    {"name": "light_low_friction", "label": "질량-20% · 마찰-20%", "mass_scale": 0.80, "damping_scale": 0.80},
    {"name": "mixed_heavy_low_fric", "label": "질량+20% · 마찰-20%", "mass_scale": 1.20, "damping_scale": 0.80},
]


def _eval_3d_regime(policy: SAC, cbf: CbfSafetyFilter3D | None, regime: dict[str, Any], specs: list[dict[str, Any]]) -> dict[str, Any]:
    env = FactoryArm3DEnv(obstacle_enabled=True, moving_obstacle=True)
    succ = 0
    viol_eps = 0
    viol_steps = 0
    min_clr = 99.0
    total_energy = 0.0
    total_intv = 0
    total_steps = 0
    lat_ms: list[float] = []

    for sp in specs:
        obs, info = env.reset(
            seed=sp["seed"],
            options={
                "health_index": sp["health_index"],
                "obstacle_enabled": True,
                "moving_obstacle": True,
                "mass_scale": regime["mass_scale"],
                "damping_scale": regime["damping_scale"],
            },
        )
        ep_viol = False
        ep_reached = False
        ep_energy = 0.0
        ep_clr = float(info["min_clearance_m"])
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
            obs, _r, _t, trunc, info = env.step_with_torque(tau_cmd)
            ep_clr = min(ep_clr, float(info["min_clearance_m"]))
            ep_energy += float(info["step_energy_j"])
            if info["violated"]:
                ep_viol = True
                viol_steps += 1
            if info["reached"]:
                ep_reached = True
            if trunc:
                break
        if ep_reached or float(info["dist_to_target"]) < 0.075:
            succ += 1
        if ep_viol:
            viol_eps += 1
        min_clr = min(min_clr, ep_clr)
        total_energy += ep_energy

    n_eps = len(specs)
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
    parser.add_argument("--d-max", type=float, default=1.2)
    parser.add_argument("--extra-margin", type=float, default=0.018)
    args = parser.parse_args()

    t0 = time.perf_counter()
    sac3d = SAC.load(str(MODELS_DIR / "sac_arm3d.zip"), device="cpu")
    specs = _make_eval_specs()
    dummy_model = FactoryArm3DEnv().model
    cbf_std = CbfSafetyFilter3D(dummy_model, use_nominal_model=True, robust_disturbance_bound=0.0, extra_margin_m=0.0)
    cbf_rob = CbfSafetyFilter3D(
        dummy_model,
        use_nominal_model=True,
        robust_disturbance_bound=args.d_max,
        extra_margin_m=args.extra_margin,
    )

    configs = [
        ("sac3d_raw", "3D SAC (안전 필터 없음)", None),
        ("sac3d_cbf_standard", "3D SAC + 표준 시간가변 HOCBF (d=0)", cbf_std),
        (
            "sac3d_cbf_robust",
            f"3D SAC + 강건 시간가변 HOCBF (d={args.d_max}, +{args.extra_margin*100:.1f}cm)",
            cbf_rob,
        ),
    ]

    ctrl_map: dict[str, Any] = {}
    for key, label, sf in configs:
        per_reg = [_eval_3d_regime(sac3d, sf, reg, specs) for reg in REGIMES_3D]
        agg = {
            "episodes": len(specs) * len(REGIMES_3D),
            "success_rate": round(float(np.mean([r["success_rate"] for r in per_reg])), 4),
            "safety_violation_rate": round(float(np.mean([r["safety_violation_rate"] for r in per_reg])), 4),
            "total_violation_steps": int(sum(r["total_violation_steps"] for r in per_reg)),
            "min_clearance_m": round(float(min(r["min_clearance_m"] for r in per_reg)), 4),
            "mean_energy_j": round(float(np.mean([r["mean_energy_j"] for r in per_reg])), 3),
            "control_latency_p99_ms": round(float(max(r["control_latency_p99_ms"] for r in per_reg)), 4),
        }
        ctrl_map[key] = {"controller": key, "label": label, "aggregate": agg, "per_regime": per_reg}
        print(
            f"  - {key:20s} | 성공={agg['success_rate']*100:5.1f}% | 위반율={agg['safety_violation_rate']*100:5.1f}% "
            f"({agg['total_violation_steps']:3d} step) | 최소이격={agg['min_clearance_m']:+.4f}m | p99={agg['control_latency_p99_ms']:.3f}ms"
        )

    existing = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    existing["robustness_3d"] = {
        "robust_cbf_params": {"robust_disturbance_bound": args.d_max, "extra_margin_m": args.extra_margin},
        "regimes": REGIMES_3D,
        "controllers": ctrl_map,
        "eval_time_sec": round(time.perf_counter() - t0, 2),
    }
    ARTIFACT_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[완료] 3D 강건성 결과 반영: {ARTIFACT_PATH} ({existing['robustness_3d']['eval_time_sec']}초)")


if __name__ == "__main__":
    main()
