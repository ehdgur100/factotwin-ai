"""예지보전 회귀(NASA PHM08 비대칭 점수·RMSE·MAE) 및 불균형 고장 분류 평가지표."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)


def nasa_phm08_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NASA C-MAPSS 공식 비대칭 점수 함수 (낮을수록 우수, 늦은 예측을 더 강하게 벌점)."""
    diff = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    # 지나치게 큰 예측 오차로 인한 exp overflow 방지
    diff = np.clip(diff, -200.0, 200.0)
    penalties = np.where(diff < 0.0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return float(np.sum(penalties))


def compute_rul_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    diff = yp - yt
    return {
        "rmse": round(float(root_mean_squared_error(yt, yp)), 4),
        "mae": round(float(mean_absolute_error(yt, yp)), 4),
        "r2": round(float(r2_score(yt, yp)), 4),
        "nasa_score": round(nasa_phm08_score(yt, yp), 2),
        "early_pred_count": int(np.sum(diff < 0)),
        "late_pred_count": int(np.sum(diff >= 0)),
        "mean_error": round(float(np.mean(diff)), 4),
    }


def find_optimal_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    cost_fn: float = 100.0,
    cost_fp: float = 5.0,
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=np.int8)
    ys = np.asarray(y_score, dtype=np.float64)
    grid = np.unique(np.quantile(ys, np.linspace(0.05, 0.995, 180)))
    if len(grid) == 0:
        return {"threshold_f1": 0.5, "threshold_cost": 0.5}

    best_f1 = -1.0
    best_f1_thr = 0.5
    best_cost = float("inf")
    best_cost_thr = 0.5

    for thr in grid:
        pred = (ys >= thr).astype(np.int8)
        f1 = float(f1_score(yt, pred, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_f1_thr = float(thr)

        fn = float(np.sum((yt == 1) & (pred == 0)))
        fp = float(np.sum((yt == 0) & (pred == 1)))
        cost = fn * cost_fn + fp * cost_fp
        if cost < best_cost:
            best_cost = cost
            best_cost_thr = float(thr)

    return {"threshold_f1": best_f1_thr, "threshold_cost": best_cost_thr}


def compute_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold_f1: float,
    threshold_cost: float,
    cost_fn: float = 100.0,
    cost_fp: float = 5.0,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int8)
    ys = np.asarray(y_score, dtype=np.float64)

    pr_auc = float(average_precision_score(yt, ys))
    roc_auc = float(roc_auc_score(yt, ys))
    fpr, tpr, _ = roc_curve(yt, ys)
    mask_1pct = fpr <= 0.01
    recall_at_1pct = float(np.max(tpr[mask_1pct])) if np.any(mask_1pct) else 0.0

    pred_f1 = (ys >= threshold_f1).astype(np.int8)
    pred_cost = (ys >= threshold_cost).astype(np.int8)
    tn = int(np.sum((yt == 0) & (pred_cost == 0)))
    fp = int(np.sum((yt == 0) & (pred_cost == 1)))
    fn = int(np.sum((yt == 1) & (pred_cost == 0)))
    tp = int(np.sum((yt == 1) & (pred_cost == 1)))
    cost_per_1k = (fn * cost_fn + fp * cost_fp) / max(1.0, len(yt)) * 1000.0

    return {
        "pr_auc": round(pr_auc, 5),
        "roc_auc": round(roc_auc, 5),
        "recall_at_fpr_1pct": round(recall_at_1pct, 5),
        "threshold_f1": round(float(threshold_f1), 6),
        "f1_at_val_threshold": round(float(f1_score(yt, pred_f1, zero_division=0)), 5),
        "precision_at_val_threshold": round(float(precision_score(yt, pred_f1, zero_division=0)), 5),
        "recall_at_val_threshold": round(float(recall_score(yt, pred_f1, zero_division=0)), 5),
        "threshold_cost": round(float(threshold_cost), 6),
        "expected_cost_per_1k": round(float(cost_per_1k), 2),
        "confusion_matrix_cost_opt": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
