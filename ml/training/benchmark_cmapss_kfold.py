"""NASA C-MAPSS FD001~FD004 5-Fold GroupKFold OOF 벤치마크 및 정규화 TCN+어텐션 하이브리드.

목적:
- 기존 FD001 단일 80/20 분할(검증 엔진 20대)에서 나타난 TCN 검증 과적합(VAL 8.30 vs TEST 12.35)을 완화합니다.
- 모든 폴드 내부에서만 KMeans(6) 운전조건 군집 정규화와 센서 평균/표준편차를 적합해 폴드 간 누수를 차단합니다.
- 3종 GBDT 블렌드 및 2종 GBDT+TCN 하이브리드 가중치를 100% 학습 엔진 OOF 예측치로만 최적화한 뒤,
  봉인된 NASA 공식 테스트셋에서 5개 폴드 평균 예측을 1회 평가합니다.

실행 예시:
    .venv/bin/python -u -m ml.training.benchmark_cmapss_kfold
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
import torch
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from ml.evaluation.metrics import compute_rul_metrics
from ml.features.multi_cmapss import (
    MULTI_REGIME_SUBSETS,
    RAW_CMAPSS_DIR,
    RUL_CLIP,
    SENSOR_COLS,
    SUBSETS,
    _attach_rul,
    _compute_causal_features,
    _fit_and_apply_regime_norm,
)
from ml.training.benchmark_cmapss_all import _search_simplex_rmse, _search_two_way_rmse
from ml.training.pytorch_rul import PyTorchRulCNN, build_sequence_windows

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase7_cmapss_kfold_benchmark.json"
N_SPLITS = 5


def _prepare_fold_features(
    tr_raw: pd.DataFrame,
    va_raw: pd.DataFrame,
    te_raw: pd.DataFrame,
    *,
    multi_regime: bool,
    active_sensors: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """폴드 학습셋 통계로만 운전조건 정규화 및 인과 롤링 피처를 생성합니다."""
    tr_n, va_n, te_n, _ = _fit_and_apply_regime_norm(
        tr_raw, va_raw, te_raw, multi_regime=multi_regime, sensors=active_sensors
    )
    tr_f = _compute_causal_features(tr_n, active_sensors)
    va_f = _compute_causal_features(va_n, active_sensors)
    te_f = _compute_causal_features(te_n, active_sensors)
    te_last = (
        te_f.sort_values(["unit_id", "cycle"])
        .groupby("unit_id", as_index=False)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )
    return tr_f, va_f, te_last


def _train_subset_gbdt_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    *,
    is_large: bool,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    val_out: dict[str, np.ndarray] = {}
    te_out: dict[str, np.ndarray] = {}
    iters: dict[str, int] = {}

    m_lgb = LGBMRegressor(
        n_estimators=1000 if is_large else 700,
        learning_rate=0.035,
        num_leaves=47 if is_large else 31,
        min_child_samples=60 if is_large else 35,
        subsample=0.80,
        subsample_freq=1,
        colsample_bytree=0.70,
        reg_alpha=0.5,
        reg_lambda=8.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    m_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
    val_out["lightgbm"] = np.clip(m_lgb.predict(X_va), 0.0, RUL_CLIP).astype(np.float32)
    te_out["lightgbm"] = np.clip(m_lgb.predict(X_te), 0.0, RUL_CLIP).astype(np.float32)
    iters["lightgbm"] = int(m_lgb.best_iteration_ or (1000 if is_large else 700))

    m_xgb = XGBRegressor(
        n_estimators=1000 if is_large else 700,
        learning_rate=0.035,
        max_depth=6 if is_large else 5,
        min_child_weight=10.0,
        subsample=0.80,
        colsample_bytree=0.65,
        reg_alpha=0.5,
        reg_lambda=6.0,
        early_stopping_rounds=40,
        random_state=seed,
        n_jobs=4,
        tree_method="hist",
    )
    m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    val_out["xgboost"] = np.clip(m_xgb.predict(X_va), 0.0, RUL_CLIP).astype(np.float32)
    te_out["xgboost"] = np.clip(m_xgb.predict(X_te), 0.0, RUL_CLIP).astype(np.float32)
    iters["xgboost"] = int((m_xgb.best_iteration + 1) if m_xgb.best_iteration is not None else 500)

    m_cb = CatBoostRegressor(
        iterations=1100 if is_large else 800,
        learning_rate=0.04,
        depth=7 if is_large else 6,
        l2_leaf_reg=8.0,
        random_seed=seed,
        verbose=False,
        thread_count=4,
    )
    m_cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=45, verbose=False)
    val_out["catboost"] = np.clip(m_cb.predict(X_va), 0.0, RUL_CLIP).astype(np.float32)
    te_out["catboost"] = np.clip(m_cb.predict(X_te), 0.0, RUL_CLIP).astype(np.float32)
    iters["catboost"] = int(m_cb.get_best_iteration() or (1100 if is_large else 800))

    return val_out, te_out, iters


def _run_subset_kfold(
    sub: str,
    active_sensors: list[str],
    feature_cols: list[str],
    seq_cols: list[str],
    *,
    selected_folds: list[int] | None = None,
    finalize: bool = True,
) -> dict[str, Any] | None:
    t0 = time.perf_counter()
    tr_all = pd.read_parquet(RAW_CMAPSS_DIR / f"train_{sub}.parquet")
    te_all = pd.read_parquet(RAW_CMAPSS_DIR / f"test_{sub}.parquet")
    rul_all = pd.read_parquet(RAW_CMAPSS_DIR / f"RUL_{sub}.parquet")

    tr_lab = _attach_rul(tr_all, is_test=False).sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    tr_lab["_orig_idx"] = np.arange(len(tr_lab), dtype=np.int32)
    te_lab = _attach_rul(te_all, is_test=True, rul_df=rul_all).sort_values(["unit_id", "cycle"]).reset_index(drop=True)

    y_all = tr_lab["rul"].to_numpy(np.float32)
    te_last_true = te_lab.groupby("unit_id", as_index=False).tail(1).sort_values("unit_id")["rul"].to_numpy(np.float32)
    n_tr = len(tr_lab)
    n_te = len(te_last_true)
    multi = sub in MULTI_REGIME_SUBSETS
    is_large = sub in ("FD002", "FD004")
    run_cnn = sub in ("FD001", "FD002")

    cache_dir = ROOT_DIR / "data" / "processed" / "cmapss_all" / "kfold_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    models_k = ("lightgbm", "xgboost", "catboost", "pytorch_1d_cnn_rul") if run_cnn else ("lightgbm", "xgboost", "catboost")

    gkf = GroupKFold(n_splits=N_SPLITS)
    groups = tr_lab["unit_id"].to_numpy()
    run_set = set(selected_folds) if selected_folds is not None else set(range(N_SPLITS))
    cnn_channels = 0

    print(f"\n[{sub}] 5-Fold GroupKFold 시작 (train={n_tr:,}행, {len(np.unique(groups))}엔진, test={n_te}엔진, CNN={run_cnn}, folds={sorted(run_set)})")
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(tr_lab, y_all, groups)):
        f_cache = cache_dir / f"{sub}_fold{fold}.npz"
        if fold not in run_set:
            continue
        if f_cache.is_file() and selected_folds is not None:
            print(f"  fold {fold + 1}/{N_SPLITS}: 캐시 재사용 ({f_cache.name})")
            continue
        ft0 = time.perf_counter()
        tr_raw = tr_lab.iloc[tr_idx].copy()
        va_raw = tr_lab.iloc[va_idx].copy()
        tr_f, va_f, te_last = _prepare_fold_features(
            tr_raw, va_raw, te_lab, multi_regime=multi, active_sensors=active_sensors
        )
        # 행 정렬 기준(_orig_idx)으로 OOF 인덱스를 정확히 복원
        va_orig = va_f["_orig_idx"].to_numpy(np.int32)
        X_tr = tr_f[feature_cols].to_numpy(np.float32)
        y_tr = tr_f["rul"].to_numpy(np.float32)
        X_va = va_f[feature_cols].to_numpy(np.float32)
        y_va = va_f["rul"].to_numpy(np.float32)
        X_te = te_last[feature_cols].to_numpy(np.float32)

        vp_map, tp_map, _ = _train_subset_gbdt_fold(
            X_tr, y_tr, X_va, y_va, X_te, is_large=is_large, seed=42 + fold
        )
        save_dict: dict[str, Any] = {
            "va_orig": va_orig,
            "elapsed": np.array([0.0], dtype=np.float64),
            "cnn_ch": np.array([0], dtype=np.int32),
        }
        for m in ("lightgbm", "xgboost", "catboost"):
            save_dict[f"va_{m}"] = vp_map[m]
            save_dict[f"te_{m}"] = tp_map[m]

        fold_msg = (
            f"  fold {fold + 1}/{N_SPLITS}: "
            f"LGB={compute_rul_metrics(y_va, vp_map['lightgbm'])['rmse']:.3f} "
            f"XGB={compute_rul_metrics(y_va, vp_map['xgboost'])['rmse']:.3f} "
            f"CB={compute_rul_metrics(y_va, vp_map['catboost'])['rmse']:.3f}"
        )

        if run_cnn:
            tr_n, va_n, te_n, _ = _fit_and_apply_regime_norm(
                tr_raw, va_raw, te_lab, multi_regime=multi, sensors=active_sensors
            )
            tr_cf = _compute_causal_features(tr_n, active_sensors)
            va_cf = _compute_causal_features(va_n, active_sensors)
            te_cf = _compute_causal_features(te_n, active_sensors)
            valid_cols = [c for c in seq_cols if c in tr_cf.columns and float(tr_cf[c].std()) > 1e-6]
            cnn_channels = len(valid_cols)

            X_tr_seq, y_tr_seq = build_sequence_windows(tr_cf, valid_cols, seq_len=30)
            X_va_seq, y_va_seq = build_sequence_windows(va_cf, valid_cols, seq_len=30)
            X_te_seq, _ = build_sequence_windows(te_cf, valid_cols, seq_len=30, last_only=True)
            cnn = PyTorchRulCNN(
                in_channels=len(valid_cols),
                hidden=64,
                dropout=0.20,
                epochs=32 if sub == "FD002" else 45,
                batch_size=256 if sub == "FD002" else 128,
                lr=1.5e-3 if sub == "FD002" else 1.1e-3,
                weight_decay=2e-3,
                patience=9 if sub == "FD002" else 12,
                seed=42 + fold,
            )
            cnn.fit(X_tr_seq, y_tr_seq, X_va_seq, y_va_seq)
            c_vp = np.clip(cnn.predict(X_va_seq), 0.0, RUL_CLIP).astype(np.float32)
            c_tp = np.clip(cnn.predict(X_te_seq), 0.0, RUL_CLIP).astype(np.float32)
            save_dict["va_cnn_orig"] = va_cf["_orig_idx"].to_numpy(np.int32)
            save_dict["va_pytorch_1d_cnn_rul"] = c_vp
            save_dict["te_pytorch_1d_cnn_rul"] = c_tp
            save_dict["cnn_ch"] = np.array([cnn_channels], dtype=np.int32)
            fold_msg += f" TCN={compute_rul_metrics(y_va_seq, c_vp)['rmse']:.3f}"

        el = time.perf_counter() - ft0
        save_dict["elapsed"] = np.array([el], dtype=np.float64)
        np.savez(f_cache, **save_dict)
        print(f"{fold_msg} ({el:.1f}s) [캐시 저장]")

    if not finalize:
        return None

    oof_preds = {m: np.zeros(n_tr, dtype=np.float32) for m in models_k}
    test_accum = {m: np.zeros(n_te, dtype=np.float32) for m in models_k}
    total_el = 0.0
    for fold in range(N_SPLITS):
        d = np.load(cache_dir / f"{sub}_fold{fold}.npz")
        va_o = d["va_orig"]
        total_el += float(d["elapsed"][0])
        for m in ("lightgbm", "xgboost", "catboost"):
            oof_preds[m][va_o] = d[f"va_{m}"]
            test_accum[m] += d[f"te_{m}"] / N_SPLITS
        if run_cnn:
            oof_preds["pytorch_1d_cnn_rul"][d["va_cnn_orig"]] = d["va_pytorch_1d_cnn_rul"]
            test_accum["pytorch_1d_cnn_rul"] += d["te_pytorch_1d_cnn_rul"] / N_SPLITS
            cnn_channels = int(d["cnn_ch"][0])

    # OOF 기반 3-way GBDT 블렌드 가중치 탐색
    gbdt_oof = {m: oof_preds[m] for m in ("lightgbm", "xgboost", "catboost")}
    weights = _search_simplex_rmse(gbdt_oof, y_all, step=0.05)
    oof_blend = np.clip(sum(weights[m] * oof_preds[m] for m in weights), 0.0, RUL_CLIP)
    te_blend = np.clip(sum(weights[m] * test_accum[m] for m in weights), 0.0, RUL_CLIP)
    oof_preds["gbdt_blend_ensemble"] = oof_blend
    test_accum["gbdt_blend_ensemble"] = te_blend

    rows: list[dict[str, Any]] = []
    for m in ("lightgbm", "xgboost", "catboost", "gbdt_blend_ensemble"):
        om = compute_rul_metrics(y_all, oof_preds[m])
        tm = compute_rul_metrics(te_last_true, test_accum[m])
        row: dict[str, Any] = {
            "model": m,
            "oof_rmse": om["rmse"],
            "test_rmse": tm["rmse"],
            "test_mae": tm["mae"],
            "test_r2": tm["r2"],
            "test_nasa_score": tm["nasa_score"],
            "oof_test_gap": round(tm["rmse"] - om["rmse"], 4),
        }
        if m == "gbdt_blend_ensemble":
            row["blend_weights"] = weights
        rows.append(row)

    if run_cnn:
        cm_oof = compute_rul_metrics(y_all, oof_preds["pytorch_1d_cnn_rul"])
        cm_te = compute_rul_metrics(te_last_true, test_accum["pytorch_1d_cnn_rul"])
        rows.append(
            {
                "model": "pytorch_1d_cnn_rul",
                "in_channels": cnn_channels,
                "dropout": 0.20,
                "weight_decay": 2e-3,
                "oof_rmse": cm_oof["rmse"],
                "test_rmse": cm_te["rmse"],
                "test_mae": cm_te["mae"],
                "test_r2": cm_te["r2"],
                "test_nasa_score": cm_te["nasa_score"],
                "oof_test_gap": round(cm_te["rmse"] - cm_oof["rmse"], 4),
            }
        )
        w_gbdt = _search_two_way_rmse(oof_blend, oof_preds["pytorch_1d_cnn_rul"], y_all, step=0.05)
        hyb_oof = np.clip(w_gbdt * oof_blend + (1.0 - w_gbdt) * oof_preds["pytorch_1d_cnn_rul"], 0.0, RUL_CLIP)
        hyb_te = np.clip(w_gbdt * te_blend + (1.0 - w_gbdt) * test_accum["pytorch_1d_cnn_rul"], 0.0, RUL_CLIP)
        hm_oof = compute_rul_metrics(y_all, hyb_oof)
        hm_te = compute_rul_metrics(te_last_true, hyb_te)
        rows.append(
            {
                "model": "gbdt_pytorch_hybrid",
                "oof_rmse": hm_oof["rmse"],
                "test_rmse": hm_te["rmse"],
                "test_mae": hm_te["mae"],
                "test_r2": hm_te["r2"],
                "test_nasa_score": hm_te["nasa_score"],
                "oof_test_gap": round(hm_te["rmse"] - hm_oof["rmse"], 4),
                "blend_weights": {"gbdt_blend_ensemble": w_gbdt, "pytorch_1d_cnn_rul": round(1.0 - w_gbdt, 4)},
            }
        )

    best_row = min(rows, key=lambda r: r["oof_rmse"])
    print(
        f"  => {sub} 5-Fold 선정({best_row['model']}): OOF_RMSE={best_row['oof_rmse']:.4f} | "
        f"TEST_RMSE={best_row['test_rmse']:.4f} | R2={best_row['test_r2']:.4f} | PHM08={best_row['test_nasa_score']:.2f}"
    )
    return {
        "regimes": 6 if multi else 1,
        "train_rows": n_tr,
        "train_engines": int(len(np.unique(groups))),
        "test_engines": n_te,
        "best_model": best_row["model"],
        "blend_weights": weights,
        "models": rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _run_unified_kfold(active_sensors: list[str], feature_cols: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    uni_cols = feature_cols + [f"is_{s}" for s in SUBSETS]
    tr_parts: list[pd.DataFrame] = []
    te_parts: list[pd.DataFrame] = []

    for sub in SUBSETS:
        tr_all = pd.read_parquet(RAW_CMAPSS_DIR / f"train_{sub}.parquet")
        te_all = pd.read_parquet(RAW_CMAPSS_DIR / f"test_{sub}.parquet")
        rul_all = pd.read_parquet(RAW_CMAPSS_DIR / f"RUL_{sub}.parquet")
        tr_lab = _attach_rul(tr_all, is_test=False)
        tr_lab["subset"] = sub
        tr_lab["global_unit_id"] = sub + "_" + tr_lab["unit_id"].astype(str)
        te_lab = _attach_rul(te_all, is_test=True, rul_df=rul_all)
        te_lab["subset"] = sub
        te_lab["global_unit_id"] = sub + "_" + te_lab["unit_id"].astype(str)
        tr_parts.append(tr_lab)
        te_parts.append(te_lab)

    all_tr = pd.concat(tr_parts, ignore_index=True).sort_values(["global_unit_id", "cycle"]).reset_index(drop=True)
    all_tr["_orig_idx"] = np.arange(len(all_tr), dtype=np.int32)
    all_te = pd.concat(te_parts, ignore_index=True).sort_values(["global_unit_id", "cycle"]).reset_index(drop=True)

    y_all = all_tr["rul"].to_numpy(np.float32)
    te_last_meta = all_te.groupby("global_unit_id", as_index=False).tail(1).sort_values("global_unit_id").reset_index(drop=True)
    y_te = te_last_meta["rul"].to_numpy(np.float32)
    te_subsets = te_last_meta["subset"].to_numpy()
    n_tr, n_te = len(all_tr), len(te_last_meta)

    oof_preds = {m: np.zeros(n_tr, dtype=np.float32) for m in ("lightgbm", "xgboost", "catboost")}
    test_accum = {m: np.zeros(n_te, dtype=np.float32) for m in ("lightgbm", "xgboost", "catboost")}
    cb_iters: list[int] = []

    gkf = GroupKFold(n_splits=N_SPLITS)
    groups = all_tr["global_unit_id"].to_numpy()
    print(f"\n[ALL 통합] 5-Fold GroupKFold 시작 (train={n_tr:,}행, test={n_te}엔진)")

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(all_tr, y_all, groups)):
        ft0 = time.perf_counter()
        tr_raw = all_tr.iloc[tr_idx]
        va_raw = all_tr.iloc[va_idx]
        f_tr_list, f_va_list, f_te_list = [], [], []
        for sub in SUBSETS:
            multi = sub in MULTI_REGIME_SUBSETS
            sub_tr, sub_va, sub_te = _prepare_fold_features(
                tr_raw[tr_raw["subset"] == sub].copy(),
                va_raw[va_raw["subset"] == sub].copy(),
                all_te[all_te["subset"] == sub].copy(),
                multi_regime=multi,
                active_sensors=active_sensors,
            )
            for df_p in (sub_tr, sub_va, sub_te):
                df_p["subset"] = sub
                for s_name in SUBSETS:
                    df_p[f"is_{s_name}"] = np.float32(1.0 if s_name == sub else 0.0)
            f_tr_list.append(sub_tr)
            f_va_list.append(sub_va)
            f_te_list.append(sub_te)

        ftr = pd.concat(f_tr_list, ignore_index=True)
        fva = pd.concat(f_va_list, ignore_index=True)
        fte = pd.concat(f_te_list, ignore_index=True).sort_values("global_unit_id").reset_index(drop=True)

        vp_map, tp_map, iters = _train_subset_gbdt_fold(
            ftr[uni_cols].to_numpy(np.float32),
            ftr["rul"].to_numpy(np.float32),
            fva[uni_cols].to_numpy(np.float32),
            fva["rul"].to_numpy(np.float32),
            fte[uni_cols].to_numpy(np.float32),
            is_large=True,
            seed=142 + fold,
        )
        cb_iters.append(iters["catboost"])
        va_orig = fva["_orig_idx"].to_numpy(np.int32)
        for m in ("lightgbm", "xgboost", "catboost"):
            oof_preds[m][va_orig] = vp_map[m]
            test_accum[m] += tp_map[m] / N_SPLITS
        print(
            f"  fold {fold + 1}/{N_SPLITS}: "
            f"LGB={compute_rul_metrics(fva['rul'].to_numpy(np.float32), vp_map['lightgbm'])['rmse']:.3f} "
            f"XGB={compute_rul_metrics(fva['rul'].to_numpy(np.float32), vp_map['xgboost'])['rmse']:.3f} "
            f"CB={compute_rul_metrics(fva['rul'].to_numpy(np.float32), vp_map['catboost'])['rmse']:.3f} "
            f"({time.perf_counter() - ft0:.1f}s)"
        )

    weights = _search_simplex_rmse(oof_preds, y_all, step=0.05)
    oof_blend = np.clip(sum(weights[m] * oof_preds[m] for m in weights), 0.0, RUL_CLIP)
    te_blend = np.clip(sum(weights[m] * test_accum[m] for m in weights), 0.0, RUL_CLIP)
    oof_preds["gbdt_blend_ensemble"] = oof_blend
    test_accum["gbdt_blend_ensemble"] = te_blend

    rows: list[dict[str, Any]] = []
    for m in ("lightgbm", "xgboost", "catboost", "gbdt_blend_ensemble"):
        om = compute_rul_metrics(y_all, oof_preds[m])
        tm = compute_rul_metrics(y_te, test_accum[m])
        row: dict[str, Any] = {
            "model": m,
            "oof_rmse": om["rmse"],
            "test_rmse": tm["rmse"],
            "test_mae": tm["mae"],
            "test_r2": tm["r2"],
            "test_nasa_score": tm["nasa_score"],
            "oof_test_gap": round(tm["rmse"] - om["rmse"], 4),
        }
        if m == "gbdt_blend_ensemble":
            row["blend_weights"] = weights
        rows.append(row)

    best_overall = min(rows, key=lambda r: r["oof_rmse"])
    best_tp = test_accum[best_overall["model"]]
    per_subset: dict[str, dict[str, Any]] = {}
    for sub in SUBSETS:
        mask = te_subsets == sub
        sm = compute_rul_metrics(y_te[mask], best_tp[mask])
        per_subset[sub] = {
            "test_engines": int(mask.sum()),
            "test_rmse": sm["rmse"],
            "test_mae": sm["mae"],
            "test_r2": sm["r2"],
            "test_nasa_score": sm["nasa_score"],
        }

    # 전체 학습 데이터로 단일 ONNX CatBoost 재학습 (반복 수는 5-Fold 평균 최적 반복 수)
    full_tr_parts, full_te_parts = [], []
    for sub in SUBSETS:
        s_tr = all_tr[all_tr["subset"] == sub].copy()
        s_te = all_te[all_te["subset"] == sub].copy()
        multi = sub in MULTI_REGIME_SUBSETS
        tr_n, _, te_n, _ = _fit_and_apply_regime_norm(s_tr, s_tr.iloc[:1].copy(), s_te, multi_regime=multi, sensors=active_sensors)
        tr_f = _compute_causal_features(tr_n, active_sensors)
        te_f = _compute_causal_features(te_n, active_sensors)
        te_l = te_f.sort_values(["unit_id", "cycle"]).groupby("unit_id", as_index=False).tail(1)
        for df_p in (tr_f, te_l):
            df_p["subset"] = sub
            for s_name in SUBSETS:
                df_p[f"is_{s_name}"] = np.float32(1.0 if s_name == sub else 0.0)
        full_tr_parts.append(tr_f)
        full_te_parts.append(te_l)

    full_tr_df = pd.concat(full_tr_parts, ignore_index=True)
    full_te_df = pd.concat(full_te_parts, ignore_index=True).sort_values("global_unit_id").reset_index(drop=True)
    full_iters = int(np.clip(round(float(np.mean(cb_iters))), 300, 1200))
    cb_full = CatBoostRegressor(
        iterations=full_iters,
        learning_rate=0.04,
        depth=7,
        l2_leaf_reg=8.0,
        random_seed=42,
        verbose=False,
        thread_count=4,
    )
    cb_full.fit(full_tr_df[uni_cols].to_numpy(np.float32), full_tr_df["rul"].to_numpy(np.float32))
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = MODELS_DIR / "cmapss_all__catboost.onnx"
    cb_full.save_model(str(onnx_path), format="onnx")
    joblib.dump({"model_name": "catboost", "model": cb_full, "feature_cols": uni_cols}, MODELS_DIR / "best_cmapss_all_gbdt.joblib")

    X_te_full = full_te_df[uni_cols].to_numpy(np.float32)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    nat_p = np.asarray(cb_full.predict(X_te_full), dtype=np.float32).reshape(-1)
    ort_p = np.asarray(sess.run(None, {inp: X_te_full})[0], dtype=np.float32).reshape(-1)
    max_diff = float(np.max(np.abs(nat_p - ort_p)))
    n = min(200, len(X_te_full))
    for i in range(15):
        sess.run(None, {inp: X_te_full[i % n : (i % n) + 1]})
    ms = []
    for i in range(n):
        ts = time.perf_counter()
        sess.run(None, {inp: X_te_full[i : i + 1]})
        ms.append((time.perf_counter() - ts) * 1000.0)

    print(
        f"  => ALL 5-Fold 선정({best_overall['model']}): OOF_RMSE={best_overall['oof_rmse']:.4f} | "
        f"TEST_RMSE={best_overall['test_rmse']:.4f} | PHM08={best_overall['test_nasa_score']:.2f} | "
        f"ONNX diff={max_diff:.2e}, p99={float(np.percentile(ms, 99)):.4f}ms"
    )
    return {
        "train_rows": n_tr,
        "test_engines": n_te,
        "best_overall_model": best_overall["model"],
        "blend_weights": weights,
        "models": rows,
        "per_subset_breakdown": per_subset,
        "full_refit_catboost_iterations": full_iters,
        "onnx_serving": {
            "model_name": "catboost",
            "onnx_file": str(onnx_path.relative_to(ROOT_DIR)),
            "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
            "max_abs_diff_vs_native": round(max_diff, 6),
            "parity_passed": max_diff < 1e-2,
            "single_p50_ms": round(float(np.percentile(ms, 50)), 4),
            "single_p99_ms": round(float(np.percentile(ms, 99)), 4),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", help="all | FD001 | FD002 | FD003 | FD004 | ALL")
    parser.add_argument("--folds", default="", help="쉼표 구분 폴드 인덱스 (예: 0,1,2)")
    parser.add_argument("--no-finalize", action="store_true", help="폴드 캐시만 저장하고 요약 병합 건너뜀")
    args = parser.parse_args()
    selected_folds = [int(x) for x in args.folds.split(",") if x.strip() != ""] if args.folds else None
    finalize = not args.no_finalize
    torch.set_num_threads(4)

    t_all = time.perf_counter()
    active_sensors = list(SENSOR_COLS)
    feature_cols = ["cycle", "regime"] + active_sensors
    for col in active_sensors:
        feature_cols.extend([f"{col}_rm5", f"{col}_rm15", f"{col}_rstd15", f"{col}_delta_init", f"{col}_trend15"])
    seq_cols = (
        ["cycle"]
        + active_sensors
        + [f"{s}_rm5" for s in active_sensors]
        + [f"{s}_delta_init" for s in active_sensors]
        + [f"{s}_trend15" for s in active_sensors]
    )

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if ARTIFACT_PATH.is_file():
        report = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
    else:
        report = {
            "experiment": "factotwin-cmapss-5fold-groupkfold",
            "n_splits": N_SPLITS,
            "split_strategy": "GroupKFold(unit_id) + 폴드 내부 KMeans(6) 정규화 적합",
            "subsets": {},
            "unified_all": None,
            "total_time_sec": 0.0,
        }

    stages = list(SUBSETS) + ["ALL"] if args.stage == "all" else [args.stage]
    for st in stages:
        if st in SUBSETS:
            res = _run_subset_kfold(st, active_sensors, feature_cols, seq_cols, selected_folds=selected_folds, finalize=finalize)
            if res is None:
                continue
            report["subsets"][st] = res
        elif st == "ALL":
            report["unified_all"] = _run_unified_kfold(active_sensors, feature_cols)
        else:
            raise ValueError(f"알 수 없는 stage: {st}")

        elapsed = sum(float(v.get("elapsed_sec", 0.0)) for v in report["subsets"].values())
        if isinstance(report.get("unified_all"), dict):
            elapsed += float(report["unified_all"].get("elapsed_sec", 0.0))
        report["total_time_sec"] = round(elapsed, 2)
        ARTIFACT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [증분 저장] {st} 반영 완료 -> {ARTIFACT_PATH}")

    print(f"\n[완료] C-MAPSS 5-Fold GroupKFold ({args.stage}): {time.perf_counter() - t_all:.1f}초")


if __name__ == "__main__":
    main()
