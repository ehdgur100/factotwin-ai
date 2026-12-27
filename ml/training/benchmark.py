"""제조 예지보전 다중 모델 정량 벤치마크 (MLflow SQLite + Optuna + GBDT 블렌드 앙상블).

Track 1 (`cmapss_fd001_rul`, 선정 기준: VAL RMSE):
  linear_ridge, random_forest, lightgbm(Optuna 20), xgboost(Optuna 20), catboost(Optuna 10),
  pytorch_1d_cnn_rul(31ch 팽창 잔차 CNN, 45 epochs), gbdt_blend_ensemble
Track 2 (`ai4i2020_failure`, 선정 기준: VAL PR-AUC):
  physics_rule_baseline, isolation_forest, logistic_regression, lightgbm(Optuna 20),
  xgboost(Optuna 20), catboost(Optuna 10), pytorch_mlp(2블록 잔차 MLP, 45 epochs),
  gbdt_blend_ensemble
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from ml.evaluation.metrics import (
    compute_classification_metrics,
    compute_rul_metrics,
    find_optimal_thresholds,
)
from ml.training.pytorch_rul import PyTorchFailureMLP, PyTorchRulCNN, build_sequence_windows

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[2]
CMAPSS_DIR = ROOT_DIR / "data" / "processed" / "cmapss_fd001"
AI4I_DIR = ROOT_DIR / "data" / "processed" / "ai4i2020"
MODELS_DIR = ROOT_DIR / "models"
MLFLOW_DB = ROOT_DIR / "mlruns" / "mlflow.db"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase2_pdm_benchmark.json"


def _measure_single_latency_ms(fn, X: np.ndarray, n_iters: int = 120) -> dict[str, float]:
    n = min(n_iters, len(X))
    for i in range(min(10, n)):
        fn(X[i : i + 1])
    times: list[float] = []
    for i in range(n):
        t0 = time.perf_counter()
        fn(X[i : i + 1])
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
    }


def _physics_rule_score_ai4i(df: pd.DataFrame) -> np.ndarray:
    """AI4I 2020 도메인 문서 기반 물리 임계치 휴리스틱 점수(0~1)."""
    temp_diff = df["temp_diff_k"].to_numpy()
    rpm = df["rotational_speed_rpm"].to_numpy()
    power = df["mech_power_w"].to_numpy()
    wear = df["tool_wear_min"].to_numpy()
    torque = df["torque_nm"].to_numpy()

    score = np.zeros(len(df), dtype=np.float64)
    score += np.where((temp_diff < 8.6) & (rpm < 1380), 0.75, 0.0)
    score += np.where((power < 3500) | (power > 9000), 0.80, 0.0)
    score += np.where((wear * torque) > 11000, 0.70, 0.0)
    score += np.where(wear >= 200, 0.40, 0.0)
    return np.clip(score, 0.0, 1.0)


def _search_simplex_weights_rmse(
    preds_val: dict[str, np.ndarray],
    y_val: np.ndarray,
    *,
    step: float = 0.05,
) -> dict[str, float]:
    """VAL RMSE를 최소화하는 3개 GBDT 볼록 가중치(합=1.0)를 격자 탐색합니다."""
    names = list(preds_val.keys())
    p0, p1, p2 = preds_val[names[0]], preds_val[names[1]], preds_val[names[2]]
    best_score = float("inf")
    best_w = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    ticks = int(round(1.0 / step))
    for i in range(ticks + 1):
        w0 = i * step
        for j in range(ticks - i + 1):
            w1 = j * step
            w2 = max(0.0, 1.0 - w0 - w1)
            blend = np.clip(w0 * p0 + w1 * p1 + w2 * p2, 0.0, 125.0)
            rmse = float(np.sqrt(np.mean((blend - y_val) ** 2)))
            if rmse < best_score:
                best_score = rmse
                best_w = (round(w0, 4), round(w1, 4), round(w2, 4))
    return {names[0]: best_w[0], names[1]: best_w[1], names[2]: best_w[2]}


def _search_simplex_weights_prauc(
    preds_val: dict[str, np.ndarray],
    y_val: np.ndarray,
    *,
    step: float = 0.05,
) -> dict[str, float]:
    """VAL PR-AUC를 최대화하는 3개 GBDT 볼록 가중치(합=1.0)를 격자 탐색합니다."""
    names = list(preds_val.keys())
    p0, p1, p2 = preds_val[names[0]], preds_val[names[1]], preds_val[names[2]]
    best_score = -1.0
    best_w = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    ticks = int(round(1.0 / step))
    for i in range(ticks + 1):
        w0 = i * step
        for j in range(ticks - i + 1):
            w1 = j * step
            w2 = max(0.0, 1.0 - w0 - w1)
            blend = w0 * p0 + w1 * p1 + w2 * p2
            ap = float(average_precision_score(y_val, blend))
            if ap > best_score:
                best_score = ap
                best_w = (round(w0, 4), round(w1, 4), round(w2, 4))
    return {names[0]: best_w[0], names[1]: best_w[1], names[2]: best_w[2]}


def run_cmapss_track() -> dict[str, Any]:
    print("\n[Track 1] NASA C-MAPSS FD001 RUL 회귀 벤치마크 (Optuna + 31ch 잔차 1D-CNN + 블렌드)")
    meta = json.loads((CMAPSS_DIR / "metadata.json").read_text(encoding="utf-8"))
    feature_cols: list[str] = meta["feature_cols"]
    active_sensors: list[str] = meta["active_sensors"]

    tr_df = pd.read_parquet(CMAPSS_DIR / "train.parquet")
    va_df = pd.read_parquet(CMAPSS_DIR / "val.parquet")
    te_last_df = pd.read_parquet(CMAPSS_DIR / "test_last.parquet")
    te_full_df = pd.read_parquet(CMAPSS_DIR / "test_full.parquet")

    X_tr = tr_df[feature_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["rul"].to_numpy(dtype=np.float32)
    X_va = va_df[feature_cols].to_numpy(dtype=np.float32)
    y_va = va_df["rul"].to_numpy(dtype=np.float32)
    X_te = te_last_df[feature_cols].to_numpy(dtype=np.float32)
    y_te = te_last_df["rul"].to_numpy(dtype=np.float32)

    results: list[dict[str, Any]] = []
    fitted_tabular: dict[str, Any] = {}
    val_preds_map: dict[str, np.ndarray] = {}
    test_preds_map: dict[str, np.ndarray] = {}
    tuned_params: dict[str, dict[str, Any]] = {}

    def _log_reg(
        name: str,
        family: str,
        val_pred: np.ndarray,
        test_pred: np.ndarray,
        elapsed: float,
        lat_fn,
        extra: dict[str, Any] | None = None,
    ) -> None:
        vp = np.clip(val_pred, 0.0, 125.0)
        tp = np.clip(test_pred, 0.0, 125.0)
        val_preds_map[name] = vp
        test_preds_map[name] = tp
        vm = compute_rul_metrics(y_va, vp)
        tm = compute_rul_metrics(y_te, tp)
        lat = _measure_single_latency_ms(lat_fn, X_te)
        with mlflow.start_run(run_name=f"cmapss_{name}"):
            mlflow.log_params({"track": "cmapss_fd001_rul", "model": name, "family": family})
            mlflow.log_metrics({
                "val_rmse": vm["rmse"],
                "val_nasa_score": vm["nasa_score"],
                "test_rmse": tm["rmse"],
                "test_mae": tm["mae"],
                "test_r2": tm["r2"],
                "test_nasa_score": tm["nasa_score"],
                "p99_ms": lat["p99_ms"],
            })
        row: dict[str, Any] = {
            "model": name,
            "family": family,
            "val_rmse": vm["rmse"],
            "val_mae": vm["mae"],
            "val_nasa_score": vm["nasa_score"],
            "rmse": tm["rmse"],
            "mae": tm["mae"],
            "r2": tm["r2"],
            "nasa_score": tm["nasa_score"],
            "early_pred_count": tm["early_pred_count"],
            "late_pred_count": tm["late_pred_count"],
            "train_time_sec": round(elapsed, 2),
            "latency_ms": lat,
        }
        if extra:
            row.update(extra)
        results.append(row)
        print(
            f"  - {name:20s} | val_RMSE={vm['rmse']:6.3f} | test_RMSE={tm['rmse']:6.3f} | "
            f"PHM08={tm['nasa_score']:8.2f} | p99={lat['p99_ms']:.3f}ms"
        )

    # 1) Ridge
    t0 = time.perf_counter()
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(X_tr, y_tr)
    _log_reg("linear_ridge", "Linear", ridge.predict(X_va), ridge.predict(X_te), time.perf_counter() - t0, ridge.predict)
    fitted_tabular["linear_ridge"] = ridge

    # 2) RandomForest
    t0 = time.perf_counter()
    rf = RandomForestRegressor(n_estimators=160, max_depth=14, min_samples_leaf=4, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    _log_reg("random_forest", "Bagging", rf.predict(X_va), rf.predict(X_te), time.perf_counter() - t0, rf.predict)
    fitted_tabular["random_forest"] = rf

    # 3) LightGBM (Optuna 20 trials)
    t0 = time.perf_counter()

    def _obj_lgb(trial: optuna.Trial) -> float:
        m = LGBMRegressor(
            n_estimators=900,
            learning_rate=trial.suggest_float("lr", 0.015, 0.08, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 63),
            min_child_samples=trial.suggest_int("min_child", 15, 80),
            subsample=trial.suggest_float("subsample", 0.65, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample", 0.55, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(35, verbose=False)],
        )
        pred = np.clip(m.predict(X_va), 0.0, 125.0)
        return float(np.sqrt(np.mean((pred - y_va) ** 2)))

    st_lgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    st_lgb.optimize(_obj_lgb, n_trials=20)
    bp_lgb = st_lgb.best_params
    tuned_params["lightgbm"] = bp_lgb
    lgbm = LGBMRegressor(
        n_estimators=900,
        learning_rate=bp_lgb["lr"],
        num_leaves=bp_lgb["num_leaves"],
        min_child_samples=bp_lgb["min_child"],
        subsample=bp_lgb["subsample"],
        subsample_freq=1,
        colsample_bytree=bp_lgb["colsample"],
        reg_alpha=bp_lgb["reg_alpha"],
        reg_lambda=bp_lgb["reg_lambda"],
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    _log_reg("lightgbm", "GBDT", lgbm.predict(X_va), lgbm.predict(X_te), time.perf_counter() - t0, lgbm.predict)
    fitted_tabular["lightgbm"] = lgbm

    # 4) XGBoost (Optuna 20 trials)
    t0 = time.perf_counter()

    def _obj_xgb(trial: optuna.Trial) -> float:
        m = XGBRegressor(
            n_estimators=900,
            learning_rate=trial.suggest_float("lr", 0.015, 0.08, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            min_child_weight=trial.suggest_float("min_child_weight", 1.0, 20.0),
            subsample=trial.suggest_float("subsample", 0.65, 1.0),
            colsample_bytree=trial.suggest_float("colsample", 0.55, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 0.5, 25.0, log=True),
            early_stopping_rounds=35,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        pred = np.clip(m.predict(X_va), 0.0, 125.0)
        return float(np.sqrt(np.mean((pred - y_va) ** 2)))

    st_xgb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    st_xgb.optimize(_obj_xgb, n_trials=20)
    bp_xgb = st_xgb.best_params
    tuned_params["xgboost"] = bp_xgb
    xgb = XGBRegressor(
        n_estimators=900,
        learning_rate=bp_xgb["lr"],
        max_depth=bp_xgb["max_depth"],
        min_child_weight=bp_xgb["min_child_weight"],
        subsample=bp_xgb["subsample"],
        colsample_bytree=bp_xgb["colsample"],
        reg_alpha=bp_xgb["reg_alpha"],
        reg_lambda=bp_xgb["reg_lambda"],
        early_stopping_rounds=35,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    _log_reg("xgboost", "GBDT", xgb.predict(X_va), xgb.predict(X_te), time.perf_counter() - t0, xgb.predict)
    fitted_tabular["xgboost"] = xgb

    # 5) CatBoost (Optuna 10 trials)
    t0 = time.perf_counter()

    def _obj_cb(trial: optuna.Trial) -> float:
        m = CatBoostRegressor(
            iterations=1000,
            learning_rate=trial.suggest_float("lr", 0.02, 0.08, log=True),
            depth=trial.suggest_int("depth", 4, 7),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            random_strength=trial.suggest_float("random_strength", 0.5, 3.0),
            random_seed=42,
            verbose=False,
            thread_count=-1,
        )
        m.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=45, verbose=False)
        pred = np.clip(m.predict(X_va), 0.0, 125.0)
        return float(np.sqrt(np.mean((pred - y_va) ** 2)))

    st_cb = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
    st_cb.optimize(_obj_cb, n_trials=10)
    bp_cb = st_cb.best_params
    tuned_params["catboost"] = bp_cb
    cb = CatBoostRegressor(
        iterations=1000,
        learning_rate=bp_cb["lr"],
        depth=bp_cb["depth"],
        l2_leaf_reg=bp_cb["l2_leaf_reg"],
        random_strength=bp_cb["random_strength"],
        random_seed=42,
        verbose=False,
        thread_count=-1,
    )
    cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=45, verbose=False)
    _log_reg("catboost", "GBDT", cb.predict(X_va), cb.predict(X_te), time.perf_counter() - t0, cb.predict)
    fitted_tabular["catboost"] = cb

    # 6) PyTorch 다중 스케일 팽창 잔차 1D-CNN (31채널 인과 시퀀스: cycle + active_sensors + *_delta_init)
    t0 = time.perf_counter()
    seq_len = 30
    seq_cols = ["cycle"] + active_sensors + [f"{s}_delta_init" for s in active_sensors]
    X_tr_seq, y_tr_seq = build_sequence_windows(tr_df, seq_cols, seq_len=seq_len)
    X_va_seq, y_va_seq = build_sequence_windows(va_df, seq_cols, seq_len=seq_len)
    X_te_seq, y_te_seq = build_sequence_windows(te_full_df, seq_cols, seq_len=seq_len, last_only=True)
    cnn = PyTorchRulCNN(in_channels=len(seq_cols), hidden=64, epochs=45, batch_size=128, lr=1.5e-3, seed=42)
    cnn.fit(X_tr_seq, y_tr_seq, X_va_seq, y_va_seq)
    cnn_val_pred = cnn.predict(X_va_seq)
    cnn_te_pred = cnn.predict(X_te_seq)
    cnn_elapsed = time.perf_counter() - t0
    cnn_lat = _measure_single_latency_ms(cnn.predict, X_te_seq)
    vm = compute_rul_metrics(y_va_seq, cnn_val_pred)
    tm = compute_rul_metrics(y_te_seq, cnn_te_pred)
    with mlflow.start_run(run_name="cmapss_pytorch_1d_cnn_rul"):
        mlflow.log_params({
            "track": "cmapss_fd001_rul",
            "model": "pytorch_1d_cnn_rul",
            "family": "DeepLearning",
            "seq_len": seq_len,
            "in_channels": len(seq_cols),
        })
        mlflow.log_metrics({
            "val_rmse": vm["rmse"],
            "test_rmse": tm["rmse"],
            "test_mae": tm["mae"],
            "test_r2": tm["r2"],
            "test_nasa_score": tm["nasa_score"],
            "p99_ms": cnn_lat["p99_ms"],
        })
    results.append({
        "model": "pytorch_1d_cnn_rul",
        "family": "DeepLearning",
        "val_rmse": vm["rmse"],
        "val_mae": vm["mae"],
        "val_nasa_score": vm["nasa_score"],
        "rmse": tm["rmse"],
        "mae": tm["mae"],
        "r2": tm["r2"],
        "nasa_score": tm["nasa_score"],
        "early_pred_count": tm["early_pred_count"],
        "late_pred_count": tm["late_pred_count"],
        "train_time_sec": round(cnn_elapsed, 2),
        "latency_ms": cnn_lat,
        "in_channels": len(seq_cols),
    })
    print(
        f"  - {'pytorch_1d_cnn_rul':20s} | val_RMSE={vm['rmse']:6.3f} | test_RMSE={tm['rmse']:6.3f} | "
        f"PHM08={tm['nasa_score']:8.2f} | p99={cnn_lat['p99_ms']:.3f}ms ({len(seq_cols)}ch)"
    )

    # 7) GBDT 3종 볼록 블렌드 앙상블 (VAL RMSE 기준 가중치 탐색)
    t0 = time.perf_counter()
    gbdt_names = ["lightgbm", "xgboost", "catboost"]
    weights = _search_simplex_weights_rmse({k: val_preds_map[k] for k in gbdt_names}, y_va, step=0.05)
    blend_val = sum(weights[k] * val_preds_map[k] for k in gbdt_names)
    blend_te = sum(weights[k] * test_preds_map[k] for k in gbdt_names)

    def _blend_single(row: np.ndarray) -> np.ndarray:
        out = np.zeros(len(row), dtype=np.float64)
        for k in gbdt_names:
            if weights[k] > 0:
                out += weights[k] * np.asarray(fitted_tabular[k].predict(row), dtype=np.float64)
        return np.clip(out, 0.0, 125.0)

    _log_reg(
        "gbdt_blend_ensemble",
        "Ensemble",
        blend_val,
        blend_te,
        time.perf_counter() - t0,
        _blend_single,
        extra={"blend_weights": weights},
    )

    # 선정 기준: val_rmse 최소 (ONNX 단일 모델 서빙용 우승 GBDT는 별도 보존)
    best_overall = min(results, key=lambda r: r["val_rmse"])["model"]
    gbdt_rows = [r for r in results if r["family"] == "GBDT"]
    best_gbdt = min(gbdt_rows, key=lambda r: r["val_rmse"])["model"]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_gbdt_path = MODELS_DIR / "best_cmapss_rul_gbdt.joblib"
    joblib.dump(
        {
            "model_name": best_gbdt,
            "model": fitted_tabular[best_gbdt],
            "feature_cols": feature_cols,
            "active_sensors": active_sensors,
        },
        best_gbdt_path,
    )
    cnn_path = MODELS_DIR / "pytorch_cmapss_1d_cnn.pt"
    torch.save(
        {
            "state_dict": cnn.net.state_dict(),
            "in_channels": len(seq_cols),
            "hidden": 64,
            "active_sensors": active_sensors,
            "seq_cols": seq_cols,
            "seq_len": seq_len,
            "mean": cnn.mean_,
            "std": cnn.std_,
        },
        cnn_path,
    )

    return {
        "track": "cmapss_fd001_rul",
        "selection_metric": "val_rmse (lower is better)",
        "feature_count": len(feature_cols),
        "active_sensor_count": len(active_sensors),
        "cnn_in_channels": len(seq_cols),
        "train_rows": int(len(tr_df)),
        "val_rows": int(len(va_df)),
        "test_last_engines": int(len(te_last_df)),
        "best_model": best_overall,
        "best_overall_model": best_overall,
        "best_gbdt_model": best_gbdt,
        "blend_weights": weights,
        "tuned_params": tuned_params,
        "best_gbdt_artifact": str(best_gbdt_path.relative_to(ROOT_DIR)),
        "pytorch_artifact": str(cnn_path.relative_to(ROOT_DIR)),
        "models": results,
    }


def run_ai4i_track() -> dict[str, Any]:
    print("\n[Track 2] UCI AI4I 2020 설비 고장 분류 벤치마크 (Optuna + 2블록 잔차 MLP + 블렌드)")
    meta = json.loads((AI4I_DIR / "metadata.json").read_text(encoding="utf-8"))
    feature_cols: list[str] = meta["feature_cols"]

    tr_df = pd.read_parquet(AI4I_DIR / "train.parquet")
    va_df = pd.read_parquet(AI4I_DIR / "val.parquet")
    te_df = pd.read_parquet(AI4I_DIR / "test.parquet")

    X_tr = tr_df[feature_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["target"].to_numpy(dtype=np.int8)
    X_va = va_df[feature_cols].to_numpy(dtype=np.float32)
    y_va = va_df["target"].to_numpy(dtype=np.int8)
    X_te = te_df[feature_cols].to_numpy(dtype=np.float32)
    y_te = te_df["target"].to_numpy(dtype=np.int8)

    pos_weight = float(np.sum(y_tr == 0) / max(1, np.sum(y_tr == 1)))
    spw_cap = min(25.0, pos_weight)
    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    val_preds_map: dict[str, np.ndarray] = {}
    test_preds_map: dict[str, np.ndarray] = {}
    tuned_params: dict[str, dict[str, Any]] = {}

    def _log_clf(
        name: str,
        family: str,
        val_p: np.ndarray,
        te_p: np.ndarray,
        elapsed: float,
        lat_fn,
        extra: dict[str, Any] | None = None,
    ) -> None:
        val_preds_map[name] = np.asarray(val_p, dtype=np.float64)
        test_preds_map[name] = np.asarray(te_p, dtype=np.float64)
        thrs = find_optimal_thresholds(y_va, val_p, cost_fn=100.0, cost_fp=5.0)
        vm = compute_classification_metrics(y_va, val_p, threshold_f1=thrs["threshold_f1"], threshold_cost=thrs["threshold_cost"])
        tm = compute_classification_metrics(y_te, te_p, threshold_f1=thrs["threshold_f1"], threshold_cost=thrs["threshold_cost"])
        lat = _measure_single_latency_ms(lat_fn, X_te)
        with mlflow.start_run(run_name=f"ai4i_{name}"):
            mlflow.log_params({"track": "ai4i2020_failure", "model": name, "family": family})
            mlflow.log_metrics({
                "val_pr_auc": vm["pr_auc"],
                "test_pr_auc": tm["pr_auc"],
                "test_roc_auc": tm["roc_auc"],
                "test_f1": tm["f1_at_val_threshold"],
                "expected_cost_per_1k": tm["expected_cost_per_1k"],
                "p99_ms": lat["p99_ms"],
            })
        row: dict[str, Any] = {
            "model": name,
            "family": family,
            "val_pr_auc": vm["pr_auc"],
            **tm,
            "train_time_sec": round(elapsed, 2),
            "latency_ms": lat,
        }
        if extra:
            row.update(extra)
        results.append(row)
        print(
            f"  - {name:22s} | val_PR={vm['pr_auc']:.5f} | test_PR={tm['pr_auc']:.5f} | "
            f"ROC={tm['roc_auc']:.5f} | p99={lat['p99_ms']:.3f}ms"
        )

    # 1) 물리 규칙 기준선
    t0 = time.perf_counter()
    _log_clf(
        "physics_rule_baseline",
        "Rule",
        _physics_rule_score_ai4i(va_df),
        _physics_rule_score_ai4i(te_df),
        time.perf_counter() - t0,
        lambda row: _physics_rule_score_ai4i(pd.DataFrame(row, columns=feature_cols)),
    )

    # 2) IsolationForest
    t0 = time.perf_counter()
    iso = make_pipeline(StandardScaler(), IsolationForest(n_estimators=200, contamination=0.034, random_state=42, n_jobs=-1))
    iso.fit(X_tr[y_tr == 0])
    _log_clf(
        "isolation_forest",
        "Unsupervised",
        -iso.decision_function(X_va),
        -iso.decision_function(X_te),
        time.perf_counter() - t0,
        lambda row: -iso.decision_function(row),
    )

    # 3) Logistic Regression
    t0 = time.perf_counter()
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    lr.fit(X_tr, y_tr)
    _log_clf("logistic_regression", "Linear", lr.predict_proba(X_va)[:, 1], lr.predict_proba(X_te)[:, 1], time.perf_counter() - t0, lambda row: lr.predict_proba(row)[:, 1])
    fitted_models["logistic_regression"] = lr

    # 4) LightGBM (Optuna 20 trials)
    t0 = time.perf_counter()

    def _obj_lgb_c(trial: optuna.Trial) -> float:
        m = LGBMClassifier(
            n_estimators=trial.suggest_int("n_estimators", 200, 700, step=50),
            learning_rate=trial.suggest_float("lr", 0.015, 0.08, log=True),
            num_leaves=trial.suggest_int("num_leaves", 7, 39),
            min_child_samples=trial.suggest_int("min_child", 5, 45),
            scale_pos_weight=trial.suggest_float("spw", 1.0, spw_cap),
            subsample=trial.suggest_float("subsample", 0.65, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample", 0.65, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 15.0, log=True),
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(X_tr, y_tr)
        return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

    st_lc = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    st_lc.optimize(_obj_lgb_c, n_trials=20)
    bp_lc = st_lc.best_params
    tuned_params["lightgbm"] = bp_lc
    lgbm_c = LGBMClassifier(
        n_estimators=bp_lc["n_estimators"],
        learning_rate=bp_lc["lr"],
        num_leaves=bp_lc["num_leaves"],
        min_child_samples=bp_lc["min_child"],
        scale_pos_weight=bp_lc["spw"],
        subsample=bp_lc["subsample"],
        subsample_freq=1,
        colsample_bytree=bp_lc["colsample"],
        reg_alpha=bp_lc["reg_alpha"],
        reg_lambda=bp_lc["reg_lambda"],
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_c.fit(X_tr, y_tr)
    _log_clf("lightgbm", "GBDT", lgbm_c.predict_proba(X_va)[:, 1], lgbm_c.predict_proba(X_te)[:, 1], time.perf_counter() - t0, lambda row: lgbm_c.predict_proba(row)[:, 1])
    fitted_models["lightgbm"] = lgbm_c

    # 5) XGBoost (Optuna 20 trials)
    t0 = time.perf_counter()

    def _obj_xgb_c(trial: optuna.Trial) -> float:
        m = XGBClassifier(
            n_estimators=trial.suggest_int("n_estimators", 200, 700, step=50),
            learning_rate=trial.suggest_float("lr", 0.015, 0.08, log=True),
            max_depth=trial.suggest_int("max_depth", 2, 6),
            min_child_weight=trial.suggest_float("min_child_weight", 0.5, 10.0),
            scale_pos_weight=trial.suggest_float("spw", 1.0, spw_cap),
            subsample=trial.suggest_float("subsample", 0.65, 1.0),
            colsample_bytree=trial.suggest_float("colsample", 0.65, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
        m.fit(X_tr, y_tr, verbose=False)
        return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

    st_xc = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    st_xc.optimize(_obj_xgb_c, n_trials=20)
    bp_xc = st_xc.best_params
    tuned_params["xgboost"] = bp_xc
    xgb_c = XGBClassifier(
        n_estimators=bp_xc["n_estimators"],
        learning_rate=bp_xc["lr"],
        max_depth=bp_xc["max_depth"],
        min_child_weight=bp_xc["min_child_weight"],
        scale_pos_weight=bp_xc["spw"],
        subsample=bp_xc["subsample"],
        colsample_bytree=bp_xc["colsample"],
        reg_alpha=bp_xc["reg_alpha"],
        reg_lambda=bp_xc["reg_lambda"],
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb_c.fit(X_tr, y_tr, verbose=False)
    _log_clf("xgboost", "GBDT", xgb_c.predict_proba(X_va)[:, 1], xgb_c.predict_proba(X_te)[:, 1], time.perf_counter() - t0, lambda row: xgb_c.predict_proba(row)[:, 1])
    fitted_models["xgboost"] = xgb_c

    # 6) CatBoost (Optuna 10 trials)
    t0 = time.perf_counter()

    def _obj_cb_c(trial: optuna.Trial) -> float:
        m = CatBoostClassifier(
            iterations=trial.suggest_int("iterations", 300, 900, step=100),
            learning_rate=trial.suggest_float("lr", 0.02, 0.08, log=True),
            depth=trial.suggest_int("depth", 3, 7),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            scale_pos_weight=trial.suggest_float("spw", 1.0, spw_cap),
            random_seed=42,
            verbose=False,
            thread_count=-1,
        )
        m.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)
        return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

    st_cc = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    st_cc.optimize(_obj_cb_c, n_trials=10)
    bp_cc = st_cc.best_params
    tuned_params["catboost"] = bp_cc
    cb_c = CatBoostClassifier(
        iterations=bp_cc["iterations"],
        learning_rate=bp_cc["lr"],
        depth=bp_cc["depth"],
        l2_leaf_reg=bp_cc["l2_leaf_reg"],
        scale_pos_weight=bp_cc["spw"],
        random_seed=42,
        verbose=False,
        thread_count=-1,
    )
    cb_c.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=50, verbose=False)
    _log_clf("catboost", "GBDT", cb_c.predict_proba(X_va)[:, 1], cb_c.predict_proba(X_te)[:, 1], time.perf_counter() - t0, lambda row: cb_c.predict_proba(row)[:, 1])
    fitted_models["catboost"] = cb_c

    # 7) PyTorch Tabular 2블록 잔차 MLP
    t0 = time.perf_counter()
    mlp = PyTorchFailureMLP(
        in_features=len(feature_cols),
        hidden=96,
        epochs=45,
        batch_size=128,
        lr=1.5e-3,
        max_pos_weight=10.0,
        seed=42,
    )
    mlp.fit(X_tr, y_tr, X_va, y_va)
    _log_clf("pytorch_mlp", "DeepLearning", mlp.predict_proba(X_va), mlp.predict_proba(X_te), time.perf_counter() - t0, mlp.predict_proba)

    # 8) GBDT 3종 볼록 블렌드 앙상블 (VAL PR-AUC 기준 가중치 탐색)
    t0 = time.perf_counter()
    gbdt_names = ["lightgbm", "xgboost", "catboost"]
    weights = _search_simplex_weights_prauc({k: val_preds_map[k] for k in gbdt_names}, y_va, step=0.05)
    blend_val = sum(weights[k] * val_preds_map[k] for k in gbdt_names)
    blend_te = sum(weights[k] * test_preds_map[k] for k in gbdt_names)

    def _blend_proba(row: np.ndarray) -> np.ndarray:
        out = np.zeros(len(row), dtype=np.float64)
        for k in gbdt_names:
            if weights[k] > 0:
                out += weights[k] * np.asarray(fitted_models[k].predict_proba(row)[:, 1], dtype=np.float64)
        return out

    _log_clf(
        "gbdt_blend_ensemble",
        "Ensemble",
        blend_val,
        blend_te,
        time.perf_counter() - t0,
        _blend_proba,
        extra={"blend_weights": weights},
    )

    best_overall = max(results, key=lambda r: r["val_pr_auc"])["model"]
    gbdt_rows = [r for r in results if r["family"] == "GBDT"]
    best_gbdt = max(gbdt_rows, key=lambda r: r["val_pr_auc"])["model"]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_gbdt_path = MODELS_DIR / "best_ai4i_failure_gbdt.joblib"
    joblib.dump(
        {"model_name": best_gbdt, "model": fitted_models[best_gbdt], "feature_cols": feature_cols},
        best_gbdt_path,
    )
    mlp_path = MODELS_DIR / "pytorch_ai4i_mlp.pt"
    torch.save(
        {
            "state_dict": mlp.net.state_dict(),
            "in_features": len(feature_cols),
            "hidden": 96,
            "mean": mlp.mean_,
            "std": mlp.std_,
        },
        mlp_path,
    )

    return {
        "track": "ai4i2020_failure",
        "selection_metric": "val_pr_auc (higher is better)",
        "feature_count": len(feature_cols),
        "train_rows": int(len(tr_df)),
        "val_rows": int(len(va_df)),
        "test_rows": int(len(te_df)),
        "test_failure_count": int(y_te.sum()),
        "best_model": best_overall,
        "best_overall_model": best_overall,
        "best_gbdt_model": best_gbdt,
        "blend_weights": weights,
        "tuned_params": tuned_params,
        "best_gbdt_artifact": str(best_gbdt_path.relative_to(ROOT_DIR)),
        "pytorch_artifact": str(mlp_path.relative_to(ROOT_DIR)),
        "models": results,
    }


def main() -> None:
    MLFLOW_DB.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{MLFLOW_DB}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("factotwin-pdm-phase2")

    t_start = time.perf_counter()
    cmapss = run_cmapss_track()
    ai4i = run_ai4i_track()

    summary = {
        "experiment": "factotwin-pdm-phase2",
        "mlflow_tracking_uri": "sqlite:///mlruns/mlflow.db",
        "cost_assumptions_ai4i": {"fn_cost": 100.0, "fp_cost": 5.0},
        "total_time_sec": round(time.perf_counter() - t_start, 2),
        "tracks": {
            "cmapss_fd001_rul": cmapss,
            "ai4i2020_failure": ai4i,
        },
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "cmapss_fd001_rul": {
            "best_model": cmapss["best_model"],
            "best_gbdt_model": cmapss["best_gbdt_model"],
            "best_gbdt_artifact": cmapss["best_gbdt_artifact"],
            "pytorch_artifact": cmapss["pytorch_artifact"],
        },
        "ai4i2020_failure": {
            "best_model": ai4i["best_model"],
            "best_gbdt_model": ai4i["best_gbdt_model"],
            "best_gbdt_artifact": ai4i["best_gbdt_artifact"],
            "pytorch_artifact": ai4i["pytorch_artifact"],
        },
    }
    (MODELS_DIR / "registry_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[완료] Phase 2 예지보전 벤치마크 저장: {ARTIFACT_PATH} ({summary['total_time_sec']}초)")


if __name__ == "__main__":
    main()
