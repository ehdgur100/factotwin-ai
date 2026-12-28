"""NASA C-MAPSS FD001~FD004 다중 운전조건 RUL 벤치마크 및 통합 ONNX 서빙 검증.

비교 항목:
1. FD002 K-Means 운전조건 정규화 Ablation (정규화 전 raw vs 정규화 후)
2. 서브셋별(FD001, FD002, FD003, FD004) GBDT 3종 + VAL 기준 블렌드 앙상블
3. FD001, FD002 대상 PyTorch 팽창 잔차 1D-CNN (35에폭) 비교
4. FD001~FD004 통합(ALL, 테스트 707대) 전역 모델 평가 및 서브셋별 분해 지표
5. 통합 우승 GBDT 모델 ONNX 변환 및 수치 동등성·지연시간 측정

실행 예시:
    .venv/bin/python -u -m ml.training.benchmark_cmapss_all
"""

from __future__ import annotations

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
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from onnxmltools import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxFloatTensorType
from xgboost import XGBRegressor

from ml.evaluation.metrics import compute_rul_metrics
from ml.training.pytorch_rul import PyTorchRulCNN, build_sequence_windows

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "processed" / "cmapss_all"
MODELS_DIR = ROOT_DIR / "models"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase5_cmapss_multi_benchmark.json"


def _search_simplex_rmse(preds_val: dict[str, np.ndarray], y_val: np.ndarray, step: float = 0.05) -> dict[str, float]:
    names = list(preds_val.keys())
    p0, p1, p2 = preds_val[names[0]], preds_val[names[1]], preds_val[names[2]]
    best_rmse = float("inf")
    best_w = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    ticks = int(round(1.0 / step))
    for i in range(ticks + 1):
        w0 = i * step
        for j in range(ticks - i + 1):
            w1 = j * step
            w2 = max(0.0, 1.0 - w0 - w1)
            blend = np.clip(w0 * p0 + w1 * p1 + w2 * p2, 0.0, 125.0)
            rmse = float(np.sqrt(np.mean((blend - y_val) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_w = (round(w0, 4), round(w1, 4), round(w2, 4))
    return {names[0]: best_w[0], names[1]: best_w[1], names[2]: best_w[2]}


def _fit_gbdt_suite(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    is_large: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, np.ndarray], dict[str, float]]:
    rows: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    val_preds: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}

    specs = [
        (
            "lightgbm",
            lambda: LGBMRegressor(
                n_estimators=1000 if is_large else 700,
                learning_rate=0.035,
                num_leaves=47 if is_large else 31,
                min_child_samples=60 if is_large else 35,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.70,
                reg_alpha=0.5,
                reg_lambda=8.0,
                random_state=42,
                n_jobs=4,
                verbose=-1,
            ),
        ),
        (
            "xgboost",
            lambda: XGBRegressor(
                n_estimators=1000 if is_large else 700,
                learning_rate=0.035,
                max_depth=6 if is_large else 5,
                min_child_weight=10.0,
                subsample=0.80,
                colsample_bytree=0.65,
                reg_alpha=0.5,
                reg_lambda=6.0,
                early_stopping_rounds=40,
                random_state=42,
                n_jobs=4,
                tree_method="hist",
            ),
        ),
        (
            "catboost",
            lambda: CatBoostRegressor(
                iterations=1100 if is_large else 800,
                learning_rate=0.04,
                depth=7 if is_large else 6,
                l2_leaf_reg=8.0,
                random_seed=42,
                verbose=False,
                thread_count=4,
            ),
        ),
    ]

    for name, ctor in specs:
        t0 = time.perf_counter()
        m = ctor()
        if name == "lightgbm":
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
        elif name == "xgboost":
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            m.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=45, verbose=False)
        sec = time.perf_counter() - t0
        vp = np.clip(m.predict(X_va), 0.0, 125.0)
        tp = np.clip(m.predict(X_te), 0.0, 125.0)
        vm = compute_rul_metrics(y_va, vp)
        tm = compute_rul_metrics(y_te, tp)
        fitted[name] = m
        val_preds[name] = vp
        test_preds[name] = tp
        rows.append(
            {
                "model": name,
                "val_rmse": vm["rmse"],
                "test_rmse": tm["rmse"],
                "test_mae": tm["mae"],
                "test_r2": tm["r2"],
                "test_nasa_score": tm["nasa_score"],
                "train_time_sec": round(sec, 2),
            }
        )

    weights = _search_simplex_rmse(val_preds, y_va)
    b_val = np.clip(sum(weights[k] * val_preds[k] for k in weights), 0.0, 125.0)
    b_te = np.clip(sum(weights[k] * test_preds[k] for k in weights), 0.0, 125.0)
    vm = compute_rul_metrics(y_va, b_val)
    tm = compute_rul_metrics(y_te, b_te)
    rows.append(
        {
            "model": "gbdt_blend_ensemble",
            "val_rmse": vm["rmse"],
            "test_rmse": tm["rmse"],
            "test_mae": tm["mae"],
            "test_r2": tm["r2"],
            "test_nasa_score": tm["nasa_score"],
            "train_time_sec": 0.0,
            "blend_weights": weights,
        }
    )
    val_preds["gbdt_blend_ensemble"] = b_val
    test_preds["gbdt_blend_ensemble"] = b_te
    return rows, fitted, val_preds, test_preds, weights


def _export_and_bench_onnx(model_name: str, model: Any, X_te: np.ndarray) -> dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = MODELS_DIR / f"cmapss_all__{model_name}.onnx"
    if model_name == "catboost":
        model.save_model(str(onnx_path), format="onnx")
    elif model_name == "xgboost":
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

    nat_p = np.asarray(model.predict(X_te), dtype=np.float32).reshape(-1)
    ort_p = np.asarray(sess.run(None, {inp: X_te})[0], dtype=np.float32).reshape(-1)
    diff = float(np.max(np.abs(nat_p - ort_p)))

    n = min(200, len(X_te))
    for i in range(15):
        sess.run(None, {inp: X_te[i % n : (i % n) + 1]})
    ms: list[float] = []
    for i in range(n):
        t0 = time.perf_counter()
        sess.run(None, {inp: X_te[i : i + 1]})
        ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "model_name": model_name,
        "onnx_file": str(onnx_path.relative_to(ROOT_DIR)),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "max_abs_diff_vs_native": round(diff, 6),
        "parity_passed": diff < 1e-2,
        "single_p50_ms": round(float(np.percentile(ms, 50)), 4),
        "single_p99_ms": round(float(np.percentile(ms, 99)), 4),
    }


def _run_subset_cnn(
    sub: str,
    seq_cols: list[str],
    *,
    epochs: int = 45,
    batch_size: int = 128,
    lr: float = 1.2e-3,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    sdir = DATA_DIR / sub
    tr_df = pd.read_parquet(sdir / "train.parquet")
    va_df = pd.read_parquet(sdir / "val.parquet")
    te_full = pd.read_parquet(sdir / "test_full.parquet")

    # 학습셋 분산이 0에 가까운 상수 채널을 동적으로 제거
    valid_cols = [c for c in seq_cols if c in tr_df.columns and float(tr_df[c].std()) > 1e-6]
    t0 = time.perf_counter()
    X_tr, y_tr = build_sequence_windows(tr_df, valid_cols, seq_len=30)
    X_va, y_va = build_sequence_windows(va_df, valid_cols, seq_len=30)
    X_te, y_te = build_sequence_windows(te_full, valid_cols, seq_len=30, last_only=True)
    cnn = PyTorchRulCNN(
        in_channels=len(valid_cols),
        hidden=64,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=5e-4,
        patience=12,
        seed=42,
    )
    cnn.fit(X_tr, y_tr, X_va, y_va)
    vp = np.clip(cnn.predict(X_va), 0.0, 125.0)
    tp = np.clip(cnn.predict(X_te), 0.0, 125.0)
    vm = compute_rul_metrics(y_va, vp)
    tm = compute_rul_metrics(y_te, tp)
    return (
        {
            "model": "pytorch_1d_cnn_rul",
            "in_channels": len(valid_cols),
            "val_rmse": vm["rmse"],
            "test_rmse": tm["rmse"],
            "test_mae": tm["mae"],
            "test_r2": tm["r2"],
            "test_nasa_score": tm["nasa_score"],
            "train_time_sec": round(time.perf_counter() - t0, 2),
        },
        vp,
        tp,
    )


def _search_two_way_rmse(p_a: np.ndarray, p_b: np.ndarray, y_val: np.ndarray, step: float = 0.05) -> float:
    best_rmse = float("inf")
    best_w = 1.0
    ticks = int(round(1.0 / step))
    for i in range(ticks + 1):
        w = i * step
        blend = np.clip(w * p_a + (1.0 - w) * p_b, 0.0, 125.0)
        rmse = float(np.sqrt(np.mean((blend - y_val) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_w = round(w, 4)
    return best_w


def main() -> None:
    t_all = time.perf_counter()
    meta = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    feat_cols: list[str] = meta["feature_cols"]
    uni_cols: list[str] = meta["unified_feature_cols"]
    active_sensors: list[str] = meta["active_sensors"]
    seq_cols = (
        ["cycle"]
        + active_sensors
        + [f"{s}_delta_init" for s in active_sensors]
        + [f"{s}_rm5" for s in active_sensors]
    )

    # 1) FD002 K-Means 운전조건 정규화 Ablation (정규화 전 vs 후)
    print("\n[1/3] FD002 운전조건 정규화 Ablation (raw vs K-Means regime norm)")
    raw_dir = DATA_DIR / "FD002_raw"
    tr_r = pd.read_parquet(raw_dir / "train.parquet")
    va_r = pd.read_parquet(raw_dir / "val.parquet")
    te_r = pd.read_parquet(raw_dir / "test_last.parquet")
    raw_rows, _, _, _, _ = _fit_gbdt_suite(
        tr_r[feat_cols].to_numpy(np.float32),
        tr_r["rul"].to_numpy(np.float32),
        va_r[feat_cols].to_numpy(np.float32),
        va_r["rul"].to_numpy(np.float32),
        te_r[feat_cols].to_numpy(np.float32),
        te_r["rul"].to_numpy(np.float32),
        is_large=True,
    )
    raw_best = min(raw_rows, key=lambda r: r["val_rmse"])
    print(f"  - FD002_raw 최고({raw_best['model']}): val_RMSE={raw_best['val_rmse']:.3f} | test_RMSE={raw_best['test_rmse']:.3f} | PHM08={raw_best['test_nasa_score']:.1f}")

    # 2) 서브셋별(FD001~FD004) 비교
    print("\n[2/3] 서브셋별(FD001~FD004) GBDT 3종 + 블렌드 (+ FD001/FD002 TCN+Attention & 하이브리드)")
    subset_results: dict[str, Any] = {}
    for sub in ("FD001", "FD002", "FD003", "FD004"):
        sdir = DATA_DIR / sub
        tr = pd.read_parquet(sdir / "train.parquet")
        va = pd.read_parquet(sdir / "val.parquet")
        te = pd.read_parquet(sdir / "test_last.parquet")
        y_va = va["rul"].to_numpy(np.float32)
        y_te = te["rul"].to_numpy(np.float32)
        is_large = sub in ("FD002", "FD004")
        rows, _, val_preds, test_preds, weights = _fit_gbdt_suite(
            tr[feat_cols].to_numpy(np.float32),
            tr["rul"].to_numpy(np.float32),
            va[feat_cols].to_numpy(np.float32),
            y_va,
            te[feat_cols].to_numpy(np.float32),
            y_te,
            is_large=is_large,
        )
        if sub in ("FD001", "FD002"):
            cnn_row, cnn_val, cnn_te = _run_subset_cnn(sub, seq_cols, epochs=45, batch_size=128, lr=1.2e-3)
            rows.append(cnn_row)
            print(
                f"  - {sub} pytorch_1d_cnn_rul ({cnn_row['in_channels']}ch TCN+Attn): "
                f"val_RMSE={cnn_row['val_rmse']:.3f} | test_RMSE={cnn_row['test_rmse']:.3f} | PHM08={cnn_row['test_nasa_score']:.1f}"
            )
            w_gbdt = _search_two_way_rmse(val_preds["gbdt_blend_ensemble"], cnn_val, y_va, step=0.05)
            h_val = np.clip(w_gbdt * val_preds["gbdt_blend_ensemble"] + (1.0 - w_gbdt) * cnn_val, 0.0, 125.0)
            h_te = np.clip(w_gbdt * test_preds["gbdt_blend_ensemble"] + (1.0 - w_gbdt) * cnn_te, 0.0, 125.0)
            h_vm = compute_rul_metrics(y_va, h_val)
            h_tm = compute_rul_metrics(y_te, h_te)
            hyb_row = {
                "model": "gbdt_pytorch_hybrid",
                "val_rmse": h_vm["rmse"],
                "test_rmse": h_tm["rmse"],
                "test_mae": h_tm["mae"],
                "test_r2": h_tm["r2"],
                "test_nasa_score": h_tm["nasa_score"],
                "train_time_sec": 0.0,
                "blend_weights": {"gbdt_blend_ensemble": w_gbdt, "pytorch_1d_cnn_rul": round(1.0 - w_gbdt, 4)},
            }
            rows.append(hyb_row)
            print(
                f"  - {sub} gbdt_pytorch_hybrid (w_gbdt={w_gbdt:.2f}): "
                f"val_RMSE={hyb_row['val_rmse']:.3f} | test_RMSE={hyb_row['test_rmse']:.3f} | PHM08={hyb_row['test_nasa_score']:.1f}"
            )

        best_row = min(rows, key=lambda r: r["val_rmse"])
        subset_results[sub] = {
            "regimes": meta["subset_summary"][sub]["regimes"],
            "train_rows": meta["subset_summary"][sub]["train_rows"],
            "val_rows": meta["subset_summary"][sub]["val_rows"],
            "test_engines": meta["subset_summary"][sub]["test_last_engines"],
            "best_model": best_row["model"],
            "blend_weights": weights,
            "models": rows,
        }
        print(
            f"  => {sub} 최고({best_row['model']}): val_RMSE={best_row['val_rmse']:.3f} | "
            f"test_RMSE={best_row['test_rmse']:.3f} | R2={best_row['test_r2']:.4f} | PHM08={best_row['test_nasa_score']:.1f}"
        )

    # 3) 통합 FD001~FD004 전역 모델
    print("\n[3/3] 통합(FD001~FD004, 테스트 707대) 전역 모델 학습 및 ONNX 검증")
    u_dir = DATA_DIR / "ALL"
    tr_u = pd.read_parquet(u_dir / "train.parquet")
    va_u = pd.read_parquet(u_dir / "val.parquet")
    te_u = pd.read_parquet(u_dir / "test_last.parquet")
    X_te_u = te_u[uni_cols].to_numpy(np.float32)
    y_te_u = te_u["rul"].to_numpy(np.float32)

    uni_rows, uni_fitted, _uni_val_preds, uni_test_preds, uni_weights = _fit_gbdt_suite(
        tr_u[uni_cols].to_numpy(np.float32),
        tr_u["rul"].to_numpy(np.float32),
        va_u[uni_cols].to_numpy(np.float32),
        va_u["rul"].to_numpy(np.float32),
        X_te_u,
        y_te_u,
        is_large=True,
    )
    uni_best_overall = min(uni_rows, key=lambda r: r["val_rmse"])
    uni_best_gbdt = min([r for r in uni_rows if r["model"] != "gbdt_blend_ensemble"], key=lambda r: r["val_rmse"])

    # 통합 모델의 서브셋별 분해 성능
    per_subset_breakdown: dict[str, dict[str, float]] = {}
    best_tp = uni_test_preds[uni_best_overall["model"]]
    for sub in ("FD001", "FD002", "FD003", "FD004"):
        mask = (te_u["subset"] == sub).to_numpy()
        sm = compute_rul_metrics(y_te_u[mask], best_tp[mask])
        per_subset_breakdown[sub] = {
            "test_engines": int(mask.sum()),
            "test_rmse": sm["rmse"],
            "test_mae": sm["mae"],
            "test_r2": sm["r2"],
            "test_nasa_score": sm["nasa_score"],
        }
        print(f"  - 통합모델 -> {sub} ({int(mask.sum())}대): RMSE={sm['rmse']:.3f} | PHM08={sm['nasa_score']:.1f}")

    # 통합 우승 GBDT ONNX 저장 및 동등성 검증
    win_name = uni_best_gbdt["model"]
    joblib.dump(
        {"model_name": win_name, "model": uni_fitted[win_name], "feature_cols": uni_cols},
        MODELS_DIR / "best_cmapss_all_gbdt.joblib",
    )
    onnx_info = _export_and_bench_onnx(win_name, uni_fitted[win_name], X_te_u)
    print(f"  [ONNX] {onnx_info['onnx_file']} | diff={onnx_info['max_abs_diff_vs_native']:.2e} | p99={onnx_info['single_p99_ms']:.4f}ms")

    fd002_norm_best = min(subset_results["FD002"]["models"], key=lambda r: r["val_rmse"])
    report = {
        "experiment": "factotwin-cmapss-multi-condition",
        "active_sensor_count": len(active_sensors),
        "dropped_constant_sensors": meta["dropped_constant_sensors"],
        "feature_count_per_subset": len(feat_cols),
        "feature_count_unified": len(uni_cols),
        "fd002_regime_norm_ablation": {
            "raw_best_model": raw_best["model"],
            "raw_val_rmse": raw_best["val_rmse"],
            "raw_test_rmse": raw_best["test_rmse"],
            "raw_phm08": raw_best["test_nasa_score"],
            "raw_models": raw_rows,
            "norm_best_model": fd002_norm_best["model"],
            "norm_val_rmse": fd002_norm_best["val_rmse"],
            "norm_test_rmse": fd002_norm_best["test_rmse"],
            "norm_phm08": fd002_norm_best["test_nasa_score"],
            "test_rmse_gain": round(raw_best["test_rmse"] - fd002_norm_best["test_rmse"], 4),
        },
        "subsets": subset_results,
        "unified_all": {
            "train_rows": meta["unified_counts"]["train_rows"],
            "val_rows": meta["unified_counts"]["val_rows"],
            "test_engines": meta["unified_counts"]["test_last_engines"],
            "best_overall_model": uni_best_overall["model"],
            "best_gbdt_model": win_name,
            "blend_weights": uni_weights,
            "models": uni_rows,
            "per_subset_breakdown": per_subset_breakdown,
            "onnx_serving": onnx_info,
        },
        "total_time_sec": round(time.perf_counter() - t_all, 2),
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[완료] C-MAPSS FD001~FD004 벤치마크 저장: {ARTIFACT_PATH} ({report['total_time_sec']}초)")


if __name__ == "__main__":
    main()
