"""제조 예지보전 다중 모델 정량 벤치마크 (MLflow SQLite + Optuna).

Track 1 (`cmapss_fd001_rul`, 선정 기준: VAL RMSE):
  linear_ridge, random_forest, lightgbm(Optuna), xgboost(Optuna), catboost, pytorch_1d_cnn_rul
Track 2 (`ai4i2020_failure`, 선정 기준: VAL PR-AUC):
  physics_rule_baseline, isolation_forest, logistic_regression, lightgbm(Optuna),
  xgboost(Optuna), catboost, pytorch_mlp
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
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
    # 워밍업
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


def run_cmapss_track() -> dict[str, Any]:
    print("\n[Track 1] NASA C-MAPSS FD001 RUL 회귀 벤치마크")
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

    def _log_reg(name: str, family: str, model: Any, val_pred: np.ndarray, test_pred: np.ndarray, elapsed: float, lat_fn) -> None:
        vp = np.clip(val_pred, 0.0, 125.0)
        tp = np.clip(test_pred, 0.0, 125.0)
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
        row = {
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
        results.append(row)
        print(f"  - {name:20s} | val_RMSE={vm['rmse']:6.3f} | test_RMSE={tm['rmse']:6.3f} | PHM08={tm['nasa_score']:8.2f} | p99={lat['p99_ms']:.3f}ms")

    # 1) Ridge
    t0 = time.perf_counter()
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(X_tr, y_tr)
    _log_reg("linear_ridge", "Linear", ridge, ridge.predict(X_va), ridge.predict(X_te), time.perf_counter() - t0, ridge.predict)
    fitted_tabular["linear_ridge"] = ridge

    # 2) RandomForest
    t0 = time.perf_counter()
    rf = RandomForestRegressor(n_estimators=160, max_depth=14, min_samples_leaf=4, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    _log_reg("random_forest", "Bagging", rf, rf.predict(X_va), rf.predict(X_te), time.perf_counter() - t0, rf.predict)
    fitted_tabular["random_forest"] = rf

    # 3) LightGBM (Optuna 8 trials)
    t0 = time.perf_counter()
    def _obj_lgb(trial: optuna.Trial) -> float:
        m = LGBMRegressor(
            n_estimators=400,
            learning_rate=trial.suggest_float("lr", 0.02, 0.08, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 63),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            colsample_bytree=trial.suggest_float("colsample", 0.6, 1.0),
            min_child_samples=trial.suggest_int("min_child", 15, 60),
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)])
        pred = np.clip(m.predict(X_va), 0.0, 125.0)
        return float(np.sqrt(np.mean((pred - y_va) ** 2)))

    st_lgb = optuna.create_study(direction="minimize")
    st_lgb.optimize(_obj_lgb, n_trials=8)
    bp = st_lgb.best_params
    lgbm = LGBMRegressor(
        n_estimators=500,
        learning_rate=bp["lr"],
        num_leaves=bp["num_leaves"],
        subsample=bp["subsample"],
        colsample_bytree=bp["colsample"],
        min_child_samples=bp["min_child"],
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(X_tr, y_tr)
    _log_reg("lightgbm", "GBDT", lgbm, lgbm.predict(X_va), lgbm.predict(X_te), time.perf_counter() - t0, lgbm.predict)
    fitted_tabular["lightgbm"] = lgbm

    # 4) XGBoost (Optuna 8 trials)
    t0 = time.perf_counter()
    def _obj_xgb(trial: optuna.Trial) -> float:
        m = XGBRegressor(
            n_estimators=450,
            learning_rate=trial.suggest_float("lr", 0.02, 0.08, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 6),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            colsample_bytree=trial.suggest_float("colsample", 0.6, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1.0, 10.0),
            early_stopping_rounds=25,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        pred = np.clip(m.predict(X_va), 0.0, 125.0)
        return float(np.sqrt(np.mean((pred - y_va) ** 2)))

    st_xgb = optuna.create_study(direction="minimize")
    st_xgb.optimize(_obj_xgb, n_trials=8)
    bp = st_xgb.best_params
    xgb = XGBRegressor(
        n_estimators=450,
        learning_rate=bp["lr"],
        max_depth=bp["max_depth"],
        subsample=bp["subsample"],
        colsample_bytree=bp["colsample"],
        reg_lambda=bp["reg_lambda"],
        early_stopping_rounds=25,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    _log_reg("xgboost", "GBDT", xgb, xgb.predict(X_va), xgb.predict(X_te), time.perf_counter() - t0, xgb.predict)
    fitted_tabular["xgboost"] = xgb

    # 5) CatBoost
    t0 = time.perf_counter()
    cb = CatBoostRegressor(
        iterations=600,
        learning_rate=0.04,
        depth=6,
        random_seed=42,
        verbose=False,
        thread_count=-1,
    )
    cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=35, verbose=False)
    _log_reg("catboost", "GBDT", cb, cb.predict(X_va), cb.predict(X_te), time.perf_counter() - t0, cb.predict)
    fitted_tabular["catboost"] = cb

    # 6) PyTorch 1D-CNN (seq_len=30 on active sensors)
    t0 = time.perf_counter()
    seq_len = 30
    X_tr_seq, y_tr_seq = build_sequence_windows(tr_df, active_sensors, seq_len=seq_len)
    X_va_seq, y_va_seq = build_sequence_windows(va_df, active_sensors, seq_len=seq_len)
    X_te_seq, y_te_seq = build_sequence_windows(te_full_df, active_sensors, seq_len=seq_len, last_only=True)
    cnn = PyTorchRulCNN(in_channels=len(active_sensors), epochs=18, batch_size=128, lr=2e-3, seed=42)
    cnn.fit(X_tr_seq, y_tr_seq, X_va_seq, y_va_seq)
    cnn_val_pred = cnn.predict(X_va_seq)
    cnn_te_pred = cnn.predict(X_te_seq)
    cnn_elapsed = time.perf_counter() - t0
    cnn_lat = _measure_single_latency_ms(cnn.predict, X_te_seq)
    vm = compute_rul_metrics(y_va_seq, cnn_val_pred)
    tm = compute_rul_metrics(y_te_seq, cnn_te_pred)
    with mlflow.start_run(run_name="cmapss_pytorch_1d_cnn_rul"):
        mlflow.log_params({"track": "cmapss_fd001_rul", "model": "pytorch_1d_cnn_rul", "family": "DeepLearning", "seq_len": seq_len})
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
    })
    print(f"  - {'pytorch_1d_cnn_rul':20s} | val_RMSE={vm['rmse']:6.3f} | test_RMSE={tm['rmse']:6.3f} | PHM08={tm['nasa_score']:8.2f} | p99={cnn_lat['p99_ms']:.3f}ms")

    # 선정 기준: val_rmse 최소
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
            "in_channels": len(active_sensors),
            "active_sensors": active_sensors,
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
        "train_rows": int(len(tr_df)),
        "val_rows": int(len(va_df)),
        "test_last_engines": int(len(te_last_df)),
        "best_model": best_overall,
        "best_gbdt_model": best_gbdt,
        "best_gbdt_artifact": str(best_gbdt_path.relative_to(ROOT_DIR)),
        "pytorch_artifact": str(cnn_path.relative_to(ROOT_DIR)),
        "models": results,
    }


def run_ai4i_track() -> dict[str, Any]:
    print("\n[Track 2] UCI AI4I 2020 설비 고장 분류 벤치마크")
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
    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    def _log_clf(name: str, family: str, val_p: np.ndarray, te_p: np.ndarray, elapsed: float, lat_fn) -> None:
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
        results.append({
            "model": name,
            "family": family,
            "val_pr_auc": vm["pr_auc"],
            **tm,
            "train_time_sec": round(elapsed, 2),
            "latency_ms": lat,
        })
        print(f"  - {name:22s} | val_PR={vm['pr_auc']:.5f} | test_PR={tm['pr_auc']:.5f} | ROC={tm['roc_auc']:.5f} | p99={lat['p99_ms']:.3f}ms")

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

    # 4) LightGBM (Optuna 8 trials)
    t0 = time.perf_counter()
    def _obj_lgb_c(trial: optuna.Trial) -> float:
        from sklearn.metrics import average_precision_score
        m = LGBMClassifier(
            n_estimators=350,
            learning_rate=trial.suggest_float("lr", 0.02, 0.09, log=True),
            num_leaves=trial.suggest_int("num_leaves", 7, 31),
            scale_pos_weight=trial.suggest_float("spw", 1.0, min(30.0, pos_weight)),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            colsample_bytree=trial.suggest_float("colsample", 0.7, 1.0),
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(X_tr, y_tr)
        return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

    st_lc = optuna.create_study(direction="maximize")
    st_lc.optimize(_obj_lgb_c, n_trials=8)
    bp = st_lc.best_params
    lgbm_c = LGBMClassifier(
        n_estimators=350,
        learning_rate=bp["lr"],
        num_leaves=bp["num_leaves"],
        scale_pos_weight=bp["spw"],
        subsample=bp["subsample"],
        colsample_bytree=bp["colsample"],
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_c.fit(X_tr, y_tr)
    _log_clf("lightgbm", "GBDT", lgbm_c.predict_proba(X_va)[:, 1], lgbm_c.predict_proba(X_te)[:, 1], time.perf_counter() - t0, lambda row: lgbm_c.predict_proba(row)[:, 1])
    fitted_models["lightgbm"] = lgbm_c

    # 5) XGBoost (Optuna 8 trials)
    t0 = time.perf_counter()
    def _obj_xgb_c(trial: optuna.Trial) -> float:
        from sklearn.metrics import average_precision_score
        m = XGBClassifier(
            n_estimators=350,
            learning_rate=trial.suggest_float("lr", 0.02, 0.09, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 6),
            scale_pos_weight=trial.suggest_float("spw", 1.0, min(30.0, pos_weight)),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            colsample_bytree=trial.suggest_float("colsample", 0.7, 1.0),
            eval_metric="aucpr",
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
        m.fit(X_tr, y_tr, verbose=False)
        return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

    st_xc = optuna.create_study(direction="maximize")
    st_xc.optimize(_obj_xgb_c, n_trials=8)
    bp = st_xc.best_params
    xgb_c = XGBClassifier(
        n_estimators=350,
        learning_rate=bp["lr"],
        max_depth=bp["max_depth"],
        scale_pos_weight=bp["spw"],
        subsample=bp["subsample"],
        colsample_bytree=bp["colsample"],
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb_c.fit(X_tr, y_tr, verbose=False)
    _log_clf("xgboost", "GBDT", xgb_c.predict_proba(X_va)[:, 1], xgb_c.predict_proba(X_te)[:, 1], time.perf_counter() - t0, lambda row: xgb_c.predict_proba(row)[:, 1])
    fitted_models["xgboost"] = xgb_c

    # 6) CatBoost
    t0 = time.perf_counter()
    cb_c = CatBoostClassifier(
        iterations=500,
        learning_rate=0.04,
        depth=5,
        auto_class_weights="Balanced",
        random_seed=42,
        verbose=False,
        thread_count=-1,
    )
    cb_c.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)
    _log_clf("catboost", "GBDT", cb_c.predict_proba(X_va)[:, 1], cb_c.predict_proba(X_te)[:, 1], time.perf_counter() - t0, lambda row: cb_c.predict_proba(row)[:, 1])
    fitted_models["catboost"] = cb_c

    # 7) PyTorch Tabular MLP
    t0 = time.perf_counter()
    mlp = PyTorchFailureMLP(in_features=len(feature_cols), epochs=24, batch_size=128, lr=2e-3, seed=42)
    mlp.fit(X_tr, y_tr, X_va, y_va)
    _log_clf("pytorch_mlp", "DeepLearning", mlp.predict_proba(X_va), mlp.predict_proba(X_te), time.perf_counter() - t0, mlp.predict_proba)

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
        "best_gbdt_model": best_gbdt,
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
        "mlflow_tracking_uri": f"sqlite:///mlruns/mlflow.db",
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
