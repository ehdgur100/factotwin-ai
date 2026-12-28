"""UCI 421 Scania APS Failure 실측 트럭 고장 예측 5-Fold OOF 벤치마크 및 ONNX 서빙 검증.

특징:
- 학습 60,000건(고장 1,000건, 1.67%) vs 공식 테스트 16,000건(고장 375건, 2.34%) 실제 분포 이동 포함.
- 공식 비대칭 비용 지표: scania_cost = 10 * FP + 500 * FN (놓친 고장은 불필요 점검의 50배).
- 히스토그램 7개 센서 그룹(ag, ay, az, ba, cn, cs, ee)의 요약 피처 + 결측률 피처를 추가.
- 5-Fold StratifiedKFold OOF에서 5종 모델 비교 -> 단조 확률 보정(raw/platt/beta, isotonic 비교) ->
  OOF 비용 최적 임계값(및 이론적 베이즈 10/510=0.0196 비교) -> 공식 테스트 1회 평가.
- 우승 단일 GBDT 모델을 Train 중앙값 대치 기반으로 ONNX 변환해 수치 동등성 및 p99 지연시간 검증.
- 대시보드 실시간 진단용 실제 테스트 트럭 12대(backend/app/data/sample_scania_trucks.json) 저장.

실행 예시:
    .venv/bin/python -u -m ml.training.benchmark_scania_aps
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
import shap
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from onnxmltools import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxFloatTensorType
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier

from ml.training.pytorch_rul import PyTorchFailureMLP

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "raw" / "scania_aps"
CACHE_DIR = ROOT_DIR / "data" / "processed" / "scania_aps" / "kfold_cache"
MODELS_DIR = ROOT_DIR / "models"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase7_scania_aps_benchmark.json"
SAMPLE_OUT_PATH = ROOT_DIR / "backend" / "app" / "data" / "sample_scania_trucks.json"

COST_FP = 10.0
COST_FN = 500.0
BAYES_THR = COST_FP / (COST_FP + COST_FN)
HIST_GROUPS = ("ag", "ay", "az", "ba", "cn", "cs", "ee")
N_SPLITS = 5


def _signed_log1p(arr: np.ndarray) -> np.ndarray:
    """히스토그램 누적값의 큰 꼬리를 완화해 선형/신경망 스케일링을 안정화합니다."""
    return (np.sign(arr) * np.log1p(np.abs(arr))).astype(np.float32)


def _add_scania_features(df: pd.DataFrame, sensor_cols: list[str]) -> pd.DataFrame:
    """결측률 및 Scania 7개 히스토그램 센서 그룹의 요약 통계를 행 단위로 추가합니다."""
    mat = df[sensor_cols].to_numpy(dtype=np.float64)
    na_mask = np.isnan(mat)
    extra: dict[str, np.ndarray] = {
        "missing_count": na_mask.sum(axis=1).astype(np.float32),
        "missing_ratio": (na_mask.mean(axis=1)).astype(np.float32),
    }
    col_set = set(sensor_cols)
    for grp in HIST_GROUPS:
        bins = [f"{grp}_00{i}" for i in range(10) if f"{grp}_00{i}" in col_set]
        if len(bins) >= 5:
            bmat = df[bins].to_numpy(dtype=np.float64)
            b_na = np.isnan(bmat).sum(axis=1).astype(np.float32)
            b_safe = np.nan_to_num(bmat, nan=0.0)
            b_sum = b_safe.sum(axis=1)
            denom = np.maximum(b_sum, 1.0)
            idx_w = np.arange(len(bins), dtype=np.float64)
            extra[f"{grp}_hist_sum"] = b_sum.astype(np.float32)
            extra[f"{grp}_hist_max_ratio"] = (b_safe.max(axis=1) / denom).astype(np.float32)
            extra[f"{grp}_hist_mean_bin"] = ((b_safe * idx_w).sum(axis=1) / denom).astype(np.float32)
            extra[f"{grp}_hist_missing"] = b_na
    return pd.concat([df[sensor_cols].reset_index(drop=True), pd.DataFrame(extra)], axis=1)


def _ece_score(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(probs[m])) - float(np.mean(y_true[m])))
    return float(ece)


def _fit_platt(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    eps = 1e-6
    pc = np.clip(p, eps, 1.0 - eps)
    z = np.log(pc / (1.0 - pc))

    def loss(params: np.ndarray) -> float:
        a, b = params
        logits = np.clip(a * z + b, -30.0, 30.0)
        q = 1.0 / (1.0 + np.exp(-logits))
        return float(-np.mean(y * np.log(np.clip(q, eps, 1.0)) + (1 - y) * np.log(np.clip(1 - q, eps, 1.0))))

    res = minimize(loss, x0=np.array([1.0, 0.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def _apply_platt(p: np.ndarray, params: tuple[float, float]) -> np.ndarray:
    eps = 1e-6
    pc = np.clip(p, eps, 1.0 - eps)
    z = np.log(pc / (1.0 - pc))
    a, b = params
    return (1.0 / (1.0 + np.exp(-np.clip(a * z + b, -30.0, 30.0)))).astype(np.float64)


def _fit_beta(p: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    eps = 1e-6
    pc = np.clip(p, eps, 1.0 - eps)
    lp = np.log(pc)
    l1p = -np.log(1.0 - pc)

    def loss(params: np.ndarray) -> float:
        a, b, c = params
        logits = np.clip(a * lp + b * l1p + c, -30.0, 30.0)
        q = 1.0 / (1.0 + np.exp(-logits))
        return float(-np.mean(y * np.log(np.clip(q, eps, 1.0)) + (1 - y) * np.log(np.clip(1 - q, eps, 1.0))))

    res = minimize(loss, x0=np.array([1.0, 1.0, 0.0]), bounds=[(0.0, 10.0), (0.0, 10.0), (-10.0, 10.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1]), float(res.x[2])


def _apply_beta(p: np.ndarray, params: tuple[float, float, float]) -> np.ndarray:
    eps = 1e-6
    pc = np.clip(p, eps, 1.0 - eps)
    a, b, c = params
    logits = np.clip(a * np.log(pc) - b * np.log(1.0 - pc) + c, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float64)


def _scania_cost(y_true: np.ndarray, pred: np.ndarray) -> tuple[float, int, int, int, int]:
    tn = int(np.sum((y_true == 0) & (pred == 0)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    tp = int(np.sum((y_true == 1) & (pred == 1)))
    return float(fp * COST_FP + fn * COST_FN), tn, fp, fn, tp


def _find_cost_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    grid = np.unique(np.concatenate([np.linspace(0.002, 0.15, 220), np.linspace(0.15, 0.85, 80)]))
    best_cost = float("inf")
    best_thr = BAYES_THR
    for thr in grid:
        cost, *_ = _scania_cost(y_true, (probs >= thr).astype(np.int8))
        if cost < best_cost:
            best_cost = cost
            best_thr = float(thr)
    return best_thr


def _calibrate_oof_and_test(
    oof_p: np.ndarray,
    y_oof: np.ndarray,
    te_p: np.ndarray,
) -> dict[str, Any]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}

    # Raw
    candidates["raw"] = (oof_p.copy(), te_p.copy(), {})

    # Platt (OOF 내부 교차보정)
    pl_oof = np.zeros_like(oof_p, dtype=np.float64)
    for i_tr, i_va in skf.split(oof_p, y_oof):
        params = _fit_platt(oof_p[i_tr], y_oof[i_tr])
        pl_oof[i_va] = _apply_platt(oof_p[i_va], params)
    pl_full = _fit_platt(oof_p, y_oof)
    candidates["platt"] = (pl_oof, _apply_platt(te_p, pl_full), {"a": round(pl_full[0], 6), "b": round(pl_full[1], 6)})

    # Beta
    bt_oof = np.zeros_like(oof_p, dtype=np.float64)
    for i_tr, i_va in skf.split(oof_p, y_oof):
        params = _fit_beta(oof_p[i_tr], y_oof[i_tr])
        bt_oof[i_va] = _apply_beta(oof_p[i_va], params)
    bt_full = _fit_beta(oof_p, y_oof)
    candidates["beta"] = (
        bt_oof,
        _apply_beta(te_p, bt_full),
        {"a": round(bt_full[0], 6), "b": round(bt_full[1], 6), "c": round(bt_full[2], 6)},
    )

    # Isotonic (비교 기준치 전용, 운영 선정 후보에서 제외)
    iso_oof = np.zeros_like(oof_p, dtype=np.float64)
    for i_tr, i_va in skf.split(oof_p, y_oof):
        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(oof_p[i_tr], y_oof[i_tr])
        iso_oof[i_va] = ir.predict(oof_p[i_va])
    ir_full = IsotonicRegression(out_of_bounds="clip")
    ir_full.fit(oof_p, y_oof)
    candidates["isotonic"] = (iso_oof, ir_full.predict(te_p), {})

    scored: dict[str, dict[str, Any]] = {}
    for name, (c_oof, _c_te, _) in candidates.items():
        thr = _find_cost_threshold(y_oof, c_oof)
        cost, *_ = _scania_cost(y_oof, (c_oof >= thr).astype(np.int8))
        scored[name] = {
            "oof_brier": round(float(brier_score_loss(y_oof, c_oof)), 6),
            "oof_ece": round(_ece_score(y_oof, c_oof), 6),
            "oof_cost": int(round(cost)),
            "threshold_cost": round(thr, 6),
        }

    # 단조 파라메트릭 보정(raw, platt, beta) 중에서만 OOF (Brier, ECE, cost) 최소 선택
    best_method = min(
        ("raw", "platt", "beta"),
        key=lambda m: (round(scored[m]["oof_brier"], 5), round(scored[m]["oof_ece"], 5), scored[m]["oof_cost"]),
    )
    return {
        "selected_method": best_method,
        "selected_params": candidates[best_method][2],
        "oof_calibrated": candidates[best_method][0],
        "test_calibrated": candidates[best_method][1],
        "threshold_cost": scored[best_method]["threshold_cost"],
        "candidates": scored,
    }


def _eval_binary(y_true: np.ndarray, probs: np.ndarray, thr_cost: float, thr_f1: float) -> dict[str, Any]:
    pr_auc = float(average_precision_score(y_true, probs))
    roc_auc = float(roc_auc_score(y_true, probs))
    fpr, tpr, _ = roc_curve(y_true, probs)
    rec_1 = float(np.max(tpr[fpr <= 0.01])) if np.any(fpr <= 0.01) else 0.0
    cost, tn, fp, fn, tp = _scania_cost(y_true, (probs >= thr_cost).astype(np.int8))
    b_cost, _, b_fp, b_fn, _ = _scania_cost(y_true, (probs >= BAYES_THR).astype(np.int8))
    f1 = float(f1_score(y_true, (probs >= thr_f1).astype(np.int8), zero_division=0))
    return {
        "pr_auc": round(pr_auc, 5),
        "roc_auc": round(roc_auc, 5),
        "recall_at_fpr_1pct": round(rec_1, 5),
        "f1": round(f1, 5),
        "brier": round(float(brier_score_loss(y_true, probs)), 6),
        "ece": round(_ece_score(y_true, probs), 6),
        "scania_cost": int(round(cost)),
        "bayes_thr_cost": int(round(b_cost)),
        "bayes_fp": b_fp,
        "bayes_fn": b_fn,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _best_f1_thr(y_true: np.ndarray, probs: np.ndarray) -> float:
    grid = np.unique(np.quantile(probs, np.linspace(0.5, 0.998, 120)))
    best_f1, best_t = -1.0, 0.5
    for t in grid:
        f = float(f1_score(y_true, (probs >= t).astype(np.int8), zero_division=0))
        if f > best_f1:
            best_f1, best_t = f, float(t)
    return best_t


def _export_scania_onnx(name: str, model: Any, X_te: np.ndarray) -> dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = MODELS_DIR / f"scania_aps__{name}.onnx"
    if name == "catboost":
        model.save_model(str(onnx_path), format="onnx")
    elif name == "xgboost":
        model.get_booster().feature_names = [f"f{i}" for i in range(X_te.shape[1])]
        om = convert_xgboost(model, initial_types=[("float_input", OnnxFloatTensorType([None, X_te.shape[1]]))])
        onnx_path.write_bytes(om.SerializeToString())
    else:
        om = convert_lightgbm(model, initial_types=[("float_input", OnnxFloatTensorType([None, X_te.shape[1]]))])
        onnx_path.write_bytes(om.SerializeToString())

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    nat_p = np.asarray(model.predict_proba(X_te)[:, 1], dtype=np.float32)
    ort_raw = sess.run(None, {inp: X_te})
    prob_out = ort_raw[1] if len(ort_raw) > 1 else ort_raw[0]
    if isinstance(prob_out, list) and prob_out and isinstance(prob_out[0], dict):
        ort_p = np.asarray([d[1] for d in prob_out], dtype=np.float32)
    else:
        arr = np.asarray(prob_out, dtype=np.float32)
        ort_p = arr[:, 1] if arr.ndim == 2 and arr.shape[1] >= 2 else arr.reshape(-1)
    max_diff = float(np.max(np.abs(nat_p - ort_p)))

    n = min(300, len(X_te))
    for i in range(20):
        sess.run(None, {inp: X_te[i % n : (i % n) + 1]})
    ms = []
    for i in range(n):
        t0 = time.perf_counter()
        sess.run(None, {inp: X_te[i : i + 1]})
        ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "model_name": name,
        "onnx_file": str(onnx_path.relative_to(ROOT_DIR)),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "max_abs_diff_vs_native": round(max_diff, 6),
        "parity_passed": max_diff < 1e-2,
        "single_p50_ms": round(float(np.percentile(ms, 50)), 4),
        "single_p99_ms": round(float(np.percentile(ms, 99)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", default="0,1,2,3,4", help="실행할 폴드 번호 목록 (예: 0,1,2)")
    parser.add_argument("--no-finalize", action="store_true", help="폴드 캐시만 저장하고 최종 집계·ONNX·SHAP은 생략")
    args = parser.parse_args()
    selected_folds = [int(x.strip()) for x in args.folds.split(",") if x.strip() != ""]

    torch.set_num_threads(4)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    tr_raw = pd.read_parquet(DATA_DIR / "train.parquet")
    te_raw = pd.read_parquet(DATA_DIR / "test.parquet")
    y_tr = tr_raw["target"].to_numpy(np.int8)
    y_te = te_raw["target"].to_numpy(np.int8)
    all_sensors = [c for c in tr_raw.columns if c != "target"]

    # 학습셋 기준 상수/전량 결측 컬럼 제거 (누수 없음)
    active_sensors = [
        c for c in all_sensors
        if tr_raw[c].notna().sum() >= 10 and float(tr_raw[c].std(skipna=True) or 0.0) > 1e-8
    ]
    dropped = sorted(set(all_sensors) - set(active_sensors))
    print(
        f"[EDA] Scania APS: train={len(tr_raw):,} (pos={int(y_tr.sum())}, {y_tr.mean()*100:.2f}%), "
        f"test={len(te_raw):,} (pos={int(y_te.sum())}, {y_te.mean()*100:.2f}%), "
        f"active={len(active_sensors)}, dropped={dropped}, folds={selected_folds}"
    )

    tr_feat_df = _add_scania_features(tr_raw, active_sensors)
    te_feat_df = _add_scania_features(te_raw, active_sensors)
    feat_cols = tr_feat_df.columns.tolist()

    # 전역 Train 중앙값 (ONNX 동등성 및 최종 서빙 대치용)
    global_med = tr_feat_df.median(numeric_only=True).fillna(0.0).to_numpy(np.float32)
    X_tr_raw_np = tr_feat_df.to_numpy(np.float32)
    X_te_raw_np = te_feat_df.to_numpy(np.float32)
    X_te_imp = np.where(np.isnan(X_te_raw_np), global_med, X_te_raw_np).astype(np.float32)
    X_tr_imp_full = np.where(np.isnan(X_tr_raw_np), global_med, X_tr_raw_np).astype(np.float32)

    missing_summary = {
        "train_overall_missing_pct": round(float(tr_raw[all_sensors].isna().mean().mean() * 100.0), 2),
        "test_overall_missing_pct": round(float(te_raw[all_sensors].isna().mean().mean() * 100.0), 2),
        "cols_over_50pct_missing": int((tr_raw[all_sensors].isna().mean() > 0.5).sum()),
    }

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    model_names = ("logistic_regression", "lightgbm", "xgboost", "catboost", "pytorch_tabular_resnet")
    splits = list(skf.split(X_tr_raw_np, y_tr))

    for fold in selected_folds:
        i_tr, i_va = splits[fold]
        cache_file = CACHE_DIR / f"fold_{fold}.npz"
        print(f"\n[Scania Fold {fold + 1}/{N_SPLITS}]")
        # 폴드 학습셋 중앙값으로만 대치 (누수 방지 + ONNX 호환)
        fold_med = np.nanmedian(X_tr_raw_np[i_tr], axis=0)
        fold_med = np.where(np.isnan(fold_med), 0.0, fold_med).astype(np.float32)
        Xtr = np.where(np.isnan(X_tr_raw_np[i_tr]), fold_med, X_tr_raw_np[i_tr]).astype(np.float32)
        Xva = np.where(np.isnan(X_tr_raw_np[i_va]), fold_med, X_tr_raw_np[i_va]).astype(np.float32)
        Xte = np.where(np.isnan(X_te_raw_np), fold_med, X_te_raw_np).astype(np.float32)
        Xtr_nn, Xva_nn, Xte_nn = _signed_log1p(Xtr), _signed_log1p(Xva), _signed_log1p(Xte)
        ytr, yva = y_tr[i_tr], y_tr[i_va]

        f_va: dict[str, np.ndarray] = {}
        f_te: dict[str, np.ndarray] = {}
        f_sec: dict[str, float] = {}
        f_iter: dict[str, int] = {}

        # 1) Logistic Regression (signed log1p 입력)
        t0 = time.perf_counter()
        lr_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.5, max_iter=400, class_weight="balanced"))])
        lr_pipe.fit(Xtr_nn, ytr)
        f_sec["logistic_regression"] = time.perf_counter() - t0
        f_va["logistic_regression"] = lr_pipe.predict_proba(Xva_nn)[:, 1]
        f_te["logistic_regression"] = lr_pipe.predict_proba(Xte_nn)[:, 1]

        # 2) LightGBM
        t0 = time.perf_counter()
        m_lgb = LGBMClassifier(
            n_estimators=1200,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.80,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=1.0,
            reg_lambda=8.0,
            random_state=42 + fold,
            n_jobs=4,
            verbose=-1,
        )
        m_lgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
        f_sec["lightgbm"] = time.perf_counter() - t0
        f_iter["lightgbm"] = int(m_lgb.best_iteration_ or 600)
        f_va["lightgbm"] = m_lgb.predict_proba(Xva)[:, 1]
        f_te["lightgbm"] = m_lgb.predict_proba(Xte)[:, 1]

        # 3) XGBoost
        t0 = time.perf_counter()
        m_xgb = XGBClassifier(
            n_estimators=1200,
            learning_rate=0.03,
            max_depth=5,
            min_child_weight=8.0,
            subsample=0.80,
            colsample_bytree=0.65,
            reg_alpha=1.0,
            reg_lambda=8.0,
            eval_metric="aucpr",
            early_stopping_rounds=50,
            tree_method="hist",
            n_jobs=4,
            random_state=42 + fold,
        )
        m_xgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        f_sec["xgboost"] = time.perf_counter() - t0
        f_iter["xgboost"] = int((m_xgb.best_iteration + 1) if m_xgb.best_iteration is not None else 600)
        f_va["xgboost"] = m_xgb.predict_proba(Xva)[:, 1]
        f_te["xgboost"] = m_xgb.predict_proba(Xte)[:, 1]

        # 4) CatBoost
        t0 = time.perf_counter()
        m_cb = CatBoostClassifier(
            iterations=1200,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=8.0,
            eval_metric="PRAUC",
            random_seed=42 + fold,
            verbose=False,
            thread_count=4,
        )
        m_cb.fit(Xtr, ytr, eval_set=(Xva, yva), early_stopping_rounds=60, verbose=False)
        f_sec["catboost"] = time.perf_counter() - t0
        f_iter["catboost"] = int(m_cb.get_best_iteration() or 600)
        f_va["catboost"] = m_cb.predict_proba(Xva)[:, 1]
        f_te["catboost"] = m_cb.predict_proba(Xte)[:, 1]

        # 5) PyTorch 잔차 MLP (signed log1p 입력)
        t0 = time.perf_counter()
        mlp = PyTorchFailureMLP(
            in_features=Xtr_nn.shape[1],
            hidden=128,
            epochs=22,
            batch_size=512,
            lr=1.2e-3,
            max_pos_weight=12.0,
            seed=42 + fold,
        )
        mlp.fit(Xtr_nn, ytr, Xva_nn, yva)
        f_sec["pytorch_tabular_resnet"] = time.perf_counter() - t0
        f_va["pytorch_tabular_resnet"] = mlp.predict_proba(Xva_nn)
        f_te["pytorch_tabular_resnet"] = mlp.predict_proba(Xte_nn)

        np.savez(
            cache_file,
            va_idx=i_va,
            **{f"va_{m}": f_va[m].astype(np.float64) for m in model_names},
            **{f"te_{m}": f_te[m].astype(np.float64) for m in model_names},
            **{f"sec_{m}": np.array([f_sec[m]], dtype=np.float64) for m in model_names},
            **{f"iter_{m}": np.array([f_iter[m]], dtype=np.int32) for m in ("lightgbm", "xgboost", "catboost")},
        )
        print(
            f"  PR-AUC | LR={average_precision_score(yva, f_va['logistic_regression']):.4f} "
            f"LGB={average_precision_score(yva, f_va['lightgbm']):.4f} "
            f"XGB={average_precision_score(yva, f_va['xgboost']):.4f} "
            f"CB={average_precision_score(yva, f_va['catboost']):.4f} "
            f"PT={average_precision_score(yva, f_va['pytorch_tabular_resnet']):.4f} "
            f"(캐시 저장: {cache_file.name})"
        )

    if args.no_finalize:
        print(f"[중간 완료] Scania APS 폴드 {selected_folds} 캐시 저장 ({time.perf_counter() - t_all:.1f}초)")
        return

    oof_raw = {m: np.zeros(len(y_tr), dtype=np.float64) for m in model_names}
    test_raw = {m: np.zeros(len(y_te), dtype=np.float64) for m in model_names}
    train_times = {m: 0.0 for m in model_names}
    best_iters: dict[str, list[int]] = {"lightgbm": [], "xgboost": [], "catboost": []}
    for fold in range(N_SPLITS):
        cache_file = CACHE_DIR / f"fold_{fold}.npz"
        if not cache_file.is_file():
            raise FileNotFoundError(f"Scania 폴드 캐시가 없습니다: {cache_file}")
        d = np.load(cache_file)
        i_va = d["va_idx"]
        for m in model_names:
            oof_raw[m][i_va] = d[f"va_{m}"]
            test_raw[m] += d[f"te_{m}"] / N_SPLITS
            train_times[m] += float(d[f"sec_{m}"][0])
        for gm in ("lightgbm", "xgboost", "catboost"):
            best_iters[gm].append(int(d[f"iter_{gm}"][0]))

    # 모델별 OOF 단조 보정 및 공식 테스트 평가
    results: list[dict[str, Any]] = []
    cal_oof: dict[str, np.ndarray] = {}
    cal_te: dict[str, np.ndarray] = {}
    cal_details: dict[str, Any] = {}

    for m in model_names:
        cal = _calibrate_oof_and_test(oof_raw[m], y_tr, test_raw[m])
        cal_oof[m] = cal["oof_calibrated"]
        cal_te[m] = cal["test_calibrated"]
        cal_details[m] = cal

        thr_f1 = _best_f1_thr(y_tr, cal["oof_calibrated"])
        raw_metrics = _eval_binary(y_te, test_raw[m], _find_cost_threshold(y_tr, oof_raw[m]), _best_f1_thr(y_tr, oof_raw[m]))
        cal_metrics = _eval_binary(y_te, cal["test_calibrated"], cal["threshold_cost"], thr_f1)
        row = {
            "model": m,
            "oof_pr_auc": round(float(average_precision_score(y_tr, oof_raw[m])), 5),
            "calibrator_method": cal["selected_method"],
            "threshold_cost": cal["threshold_cost"],
            "threshold_f1": round(thr_f1, 6),
            "raw_test": raw_metrics,
            "calibrated_test": cal_metrics,
            "calibration_candidates_oof": cal["candidates"],
            "train_time_sec": round(train_times[m], 2),
        }
        results.append(row)
        print(
            f"  [요약] {m:24s} ({cal['selected_method']:5s}) | PR={cal_metrics['pr_auc']:.5f} | "
            f"Brier={raw_metrics['brier']:.5f}->{cal_metrics['brier']:.5f} | "
            f"비용={cal_metrics['scania_cost']:,} (Bayes={cal_metrics['bayes_thr_cost']:,}, FN={cal_metrics['confusion_matrix']['fn']})"
        )

    # OOF 기반 GBDT+PyTorch 보정 앙상블 탐색
    ens_models = ("lightgbm", "xgboost", "catboost", "pytorch_tabular_resnet")
    best_ens_cost = float("inf")
    best_ens_pr = -1.0
    best_w = {"lightgbm": 0.25, "xgboost": 0.25, "catboost": 0.4, "pytorch_tabular_resnet": 0.1}
    for w_lgb in (0.0, 0.15, 0.30, 0.45):
        for w_xgb in (0.0, 0.15, 0.30, 0.45):
            for w_pt in (0.0, 0.10, 0.20):
                w_cb = round(1.0 - w_lgb - w_xgb - w_pt, 4)
                if w_cb < 0.0:
                    continue
                p_o = w_lgb * cal_oof["lightgbm"] + w_xgb * cal_oof["xgboost"] + w_cb * cal_oof["catboost"] + w_pt * cal_oof["pytorch_tabular_resnet"]
                pr = float(average_precision_score(y_tr, p_o))
                c_thr = _find_cost_threshold(y_tr, p_o)
                cost, *_ = _scania_cost(y_tr, (p_o >= c_thr).astype(np.int8))
                if pr > best_ens_pr + 1e-5 or (abs(pr - best_ens_pr) <= 1e-5 and cost < best_ens_cost):
                    best_ens_pr = pr
                    best_ens_cost = cost
                    best_w = {"lightgbm": w_lgb, "xgboost": w_xgb, "catboost": w_cb, "pytorch_tabular_resnet": w_pt}

    ens_oof = sum(best_w[k] * cal_oof[k] for k in ens_models)
    ens_te = sum(best_w[k] * cal_te[k] for k in ens_models)
    ens_thr_cost = _find_cost_threshold(y_tr, ens_oof)
    ens_thr_f1 = _best_f1_thr(y_tr, ens_oof)
    ens_metrics = _eval_binary(y_te, ens_te, ens_thr_cost, ens_thr_f1)
    results.append(
        {
            "model": "calibrated_gbdt_pt_blend",
            "oof_pr_auc": round(float(average_precision_score(y_tr, ens_oof)), 5),
            "calibrator_method": "ensemble",
            "blend_weights": best_w,
            "threshold_cost": round(ens_thr_cost, 6),
            "threshold_f1": round(ens_thr_f1, 6),
            "raw_test": ens_metrics,
            "calibrated_test": ens_metrics,
            "train_time_sec": 0.0,
        }
    )
    print(
        f"  [앙상블] {best_w} | TEST PR={ens_metrics['pr_auc']:.5f} | "
        f"비용={ens_metrics['scania_cost']:,} (Bayes={ens_metrics['bayes_thr_cost']:,})"
    )

    # 우승 단일 GBDT 선정 (OOF PR-AUC 기준) -> 전체 학습 재적합 + ONNX 변환 + SHAP
    win_gbdt_row = max([r for r in results if r["model"] in ("lightgbm", "xgboost", "catboost")], key=lambda r: r["oof_pr_auc"])
    win_name = win_gbdt_row["model"]
    mean_it = int(np.clip(round(float(np.mean(best_iters[win_name]))), 150, 1200))
    if win_name == "catboost":
        win_model: Any = CatBoostClassifier(iterations=mean_it, learning_rate=0.04, depth=6, l2_leaf_reg=8.0, random_seed=42, verbose=False, thread_count=4)
    elif win_name == "xgboost":
        win_model = XGBClassifier(n_estimators=mean_it, learning_rate=0.03, max_depth=5, min_child_weight=8.0, subsample=0.80, colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=8.0, tree_method="hist", n_jobs=4, random_state=42)
    else:
        win_model = LGBMClassifier(n_estimators=mean_it, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.80, subsample_freq=1, colsample_bytree=0.65, reg_alpha=1.0, reg_lambda=8.0, random_state=42, n_jobs=4, verbose=-1)
    win_model.fit(X_tr_imp_full, y_tr)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model_name": win_name, "model": win_model, "feature_cols": feat_cols}, MODELS_DIR / "best_scania_aps.joblib")
    onnx_info = _export_scania_onnx(win_name, win_model, X_te_imp)
    print(f"  [ONNX] {onnx_info['onnx_file']} | diff={onnx_info['max_abs_diff_vs_native']:.2e} | p99={onnx_info['single_p99_ms']:.4f}ms")

    # 전역 TreeSHAP Top-10
    explainer = shap.TreeExplainer(win_model)
    shap_sample = X_te_imp[: min(1500, len(X_te_imp))]
    sv = explainer.shap_values(shap_sample)
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.mean(np.abs(np.asarray(sv, dtype=np.float64)), axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:10]
    global_top_shap = [{"feature": feat_cols[i], "mean_abs_shap": round(float(mean_abs[i]), 5)} for i in top_idx]

    # 실시간 진단용 테스트 트럭 12대 추출 (고장 4 / 경계 4 / 정상 4)
    # ONNX 서빙 모델(win_model)과 Cached Baseline Fallback이 일치하도록 win_model 확률 + 선택 보정기를 적용
    win_method = str(cal_details[win_name]["selected_method"])
    win_params = cal_details[win_name]["selected_params"]
    win_raw_te = np.asarray(win_model.predict_proba(X_te_imp)[:, 1], dtype=np.float64)
    if win_method == "platt":
        win_srv_te = _apply_platt(win_raw_te, (float(win_params["a"]), float(win_params["b"])))
    elif win_method == "beta":
        win_srv_te = _apply_beta(win_raw_te, (float(win_params["a"]), float(win_params["b"]), float(win_params["c"])))
    else:
        win_srv_te = np.clip(win_raw_te, 0.0, 1.0)
    win_thr = cal_details[win_name]["threshold_cost"]
    pos_idx = np.where(y_te == 1)[0]
    neg_idx = np.where(y_te == 0)[0]
    pos_sorted = pos_idx[np.argsort(win_srv_te[pos_idx])[::-1]]
    neg_by_thr = neg_idx[np.argsort(np.abs(win_srv_te[neg_idx] - win_thr))]
    neg_safe = neg_idx[np.argsort(win_srv_te[neg_idx])]

    picked = [
        *[("APS 고장", int(i)) for i in pos_sorted[:2]],
        *[("APS 고장", int(i)) for i in pos_sorted[len(pos_sorted) // 2 : len(pos_sorted) // 2 + 2]],
        *[("경계 점검", int(i)) for i in neg_by_thr[:4]],
        *[("정상 운행", int(i)) for i in neg_safe[:4]],
    ]
    sample_trucks = []
    for k, (tag, idx) in enumerate(picked, start=1):
        row_vec = X_te_imp[idx]
        sv_row = explainer.shap_values(row_vec.reshape(1, -1))
        if isinstance(sv_row, list):
            sv_row = sv_row[1]
        sv_1d = np.asarray(sv_row, dtype=np.float64).reshape(-1)
        t_idx = np.argsort(np.abs(sv_1d))[::-1][:5]
        sample_trucks.append(
            {
                "truck_id": f"SCN-{idx:05d}",
                "group_tag": tag,
                "true_label": int(y_te[idx]),
                "missing_ratio": round(float(te_feat_df.iloc[idx]["missing_ratio"]), 4),
                "cached_prob": round(float(win_srv_te[idx]), 5),
                "features": {feat_cols[j]: round(float(row_vec[j]), 4) for j in range(len(feat_cols))},
                "top_sensors": [{"feature": feat_cols[j], "contribution": round(float(sv_1d[j]), 4)} for j in t_idx],
            }
        )
    SAMPLE_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_OUT_PATH.write_text(
        json.dumps(
            {
                "model_name": win_name,
                "onnx_file": onnx_info["onnx_file"],
                "calibrator_method": cal_details[win_name]["selected_method"],
                "calibrator_params": cal_details[win_name]["selected_params"],
                "threshold_cost": win_thr,
                "feature_cols": feat_cols,
                "trucks": sample_trucks,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    best_overall = max(results, key=lambda r: r["oof_pr_auc"])
    report = {
        "experiment": "factotwin-scania-aps-5fold",
        "dataset": {
            "source": "UCI 421 APS Failure at Scania Trucks",
            "train_rows": int(len(y_tr)),
            "train_pos": int(y_tr.sum()),
            "train_pos_pct": round(float(y_tr.mean() * 100.0), 3),
            "test_rows": int(len(y_te)),
            "test_pos": int(y_te.sum()),
            "test_pos_pct": round(float(y_te.mean() * 100.0), 3),
            "sensor_count_raw": len(all_sensors),
            "feature_count_used": len(feat_cols),
            "dropped_cols": dropped,
            "missing_summary": missing_summary,
        },
        "cost_matrix": {"fp_cost": COST_FP, "fn_cost": COST_FN, "bayes_threshold": round(BAYES_THR, 5)},
        "best_overall_model": best_overall["model"],
        "best_gbdt_model": win_name,
        "models": results,
        "global_top_10_shap": global_top_shap,
        "onnx_serving": onnx_info,
        "total_time_sec": round(time.perf_counter() - t_all, 2),
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[완료] Scania APS 벤치마크 저장: {ARTIFACT_PATH} ({report['total_time_sec']}초)")


if __name__ == "__main__":
    main()
