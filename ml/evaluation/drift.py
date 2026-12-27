"""Population Stability Index (PSI) 기반 학습-테스트 센서 분포 드리프트 진단 모듈."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_psi(expected: np.ndarray, actual: np.ndarray, *, bins: int = 10, eps: float = 1e-6) -> float:
    exp_arr = np.asarray(expected, dtype=np.float64)
    act_arr = np.asarray(actual, dtype=np.float64)
    exp_arr = exp_arr[np.isfinite(exp_arr)]
    act_arr = act_arr[np.isfinite(act_arr)]
    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp_arr, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    exp_pct = np.clip(exp_counts / max(1, exp_counts.sum()), eps, 1.0)
    act_pct = np.clip(act_counts / max(1, act_counts.sum()), eps, 1.0)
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
