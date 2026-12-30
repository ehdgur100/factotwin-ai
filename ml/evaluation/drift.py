"""Population Stability Index (PSI) 기반 학습-테스트 센서 분포 드리프트 진단 모듈."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_psi(expected: np.ndarray, actual: np.ndarray, *, bins: int = 10, eps: float = 1e-6) -> float:
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    exp_fin = exp[np.isfinite(exp)]
    act_fin = act[np.isfinite(act)]
    exp_miss = int(len(exp) - len(exp_fin))
    act_miss = int(len(act) - len(act_fin))

    uniq_exp = np.unique(exp_fin) if len(exp_fin) > 0 else np.array([], dtype=np.float64)
    if len(uniq_exp) == 0 and exp_miss == 0:
        return 0.0

    if len(uniq_exp) <= bins:
        exp_counts_list = [int(np.sum(exp_fin == val)) for val in uniq_exp]
        act_counts_list = [int(np.sum(act_fin == val)) for val in uniq_exp]
        unseen_act = int(np.sum(~np.isin(act_fin, uniq_exp))) if len(act_fin) > 0 else 0
        if unseen_act > 0:
            exp_counts_list.append(0)
            act_counts_list.append(unseen_act)
        if exp_miss > 0 or act_miss > 0:
            exp_counts_list.append(exp_miss)
            act_counts_list.append(act_miss)
        if len(exp_counts_list) < 2:
            return 0.0
        exp_counts = np.asarray(exp_counts_list, dtype=np.float64)
        act_counts = np.asarray(act_counts_list, dtype=np.float64)
    else:
        edges = np.unique(np.quantile(exp_fin, np.linspace(0.0, 1.0, bins + 1)))
        if len(edges) < 3:
            lo = float(np.min(exp_fin))
            hi = float(np.max(exp_fin))
            if hi <= lo:
                return 0.0
            edges = np.linspace(lo, hi, bins + 1)
        edges[0] = -np.inf
        edges[-1] = np.inf
        ec, _ = np.histogram(exp_fin, bins=edges)
        ac, _ = np.histogram(act_fin, bins=edges)
        exp_counts = ec.astype(np.float64)
        act_counts = ac.astype(np.float64)
        if exp_miss > 0 or act_miss > 0:
            exp_counts = np.append(exp_counts, float(exp_miss))
            act_counts = np.append(act_counts, float(act_miss))

    exp_pct = np.clip(exp_counts / max(1.0, float(len(exp))), eps, 1.0)
    act_pct = np.clip(act_counts / max(1.0, float(len(act))), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def classify_psi_status(psi: float) -> str:
    if psi < 0.10:
        return "안정"
    if psi < 0.25:
        return "주의"
    return "드리프트 경보"


def audit_dataset_drift(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    train_scores: np.ndarray,
    test_scores: np.ndarray,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for col in feature_cols:
        psi = compute_psi(train_df[col].to_numpy(), test_df[col].to_numpy())
        rows.append(
            {
                "feature": col,
                "psi": round(psi, 5),
                "status": classify_psi_status(psi),
            }
        )
    rows_sorted = sorted(rows, key=lambda x: x["psi"], reverse=True)
    score_psi = compute_psi(train_scores, test_scores)

    return {
        "feature_count": len(feature_cols),
        "alert_feature_count": sum(1 for r in rows if r["status"] == "드리프트 경보"),
        "warning_feature_count": sum(1 for r in rows if r["status"] == "주의"),
        "top_drifted_features": rows_sorted[:10],
        "prediction_score_psi": {
            "psi": round(score_psi, 5),
            "status": classify_psi_status(score_psi),
        },
    }
