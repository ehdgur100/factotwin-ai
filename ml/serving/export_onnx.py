"""Phase 2 우승 모델 ONNX 변환, 수치 동등성 검증 및 batch=1 서빙 레이턴시 비교."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxmltools import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxFloatTensorType

from ml.training.pytorch_rul import TemporalCNN1DNet, build_sequence_windows

ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"
CMAPSS_DIR = ROOT_DIR / "data" / "processed" / "cmapss_fd001"
AI4I_DIR = ROOT_DIR / "data" / "processed" / "ai4i2020"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase2_serving_benchmark.json"


def _extract_ort_positive_proba(outputs: list[Any]) -> np.ndarray:
    prob_out = outputs[1] if len(outputs) > 1 else outputs[0]
    if isinstance(prob_out, list) and prob_out and isinstance(prob_out[0], dict):
        return np.asarray([float(row[1]) for row in prob_out], dtype=np.float32)
    arr = np.asarray(prob_out, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, 1]
    return arr.reshape(-1)


def _export_gbdt_to_onnx(model_name: str, model: Any, n_features: int, out_path: Path) -> None:
    if model_name == "catboost":
        model.save_model(str(out_path), format="onnx")
        return
    init_types = [("float_input", OnnxFloatTensorType([None, n_features]))]
    if model_name == "xgboost":
        # XGBoost onnxmltools 변환 시 피처 이름을 f0..f{n-1}으로 맞춰 충돌 방지
        onnx_model = convert_xgboost(model, initial_types=init_types)
    elif model_name == "lightgbm":
        onnx_model = convert_lightgbm(model, initial_types=init_types)
    else:
        raise ValueError(f"지원하지 않는 GBDT ONNX 변환 대상: {model_name}")
    out_path.write_bytes(onnx_model.SerializeToString())


def _create_single_thread_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _bench_single(fn, X: np.ndarray, n_iters: int = 200) -> dict[str, float]:
    n = min(n_iters, len(X))
    for i in range(min(15, n)):
        fn(X[i : i + 1])
    ms: list[float] = []
    for i in range(n):
        t0 = time.perf_counter()
        fn(X[i : i + 1])
        ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


def main() -> None:
    manifest = json.loads((MODELS_DIR / "registry_manifest.json").read_text(encoding="utf-8"))
    results: dict[str, Any] = {}

    # 1) C-MAPSS 우승 GBDT 회귀 모델 ONNX 변환
    cm_info = manifest["cmapss_fd001_rul"]
    cm_bundle = joblib.load(ROOT_DIR / cm_info["best_gbdt_artifact"])
    cm_name = cm_bundle["model_name"]
    cm_model = cm_bundle["model"]
    cm_cols = cm_bundle["feature_cols"]
    X_cm = pd.read_parquet(CMAPSS_DIR / "test_last.parquet")[cm_cols].to_numpy(dtype=np.float32)

    cm_onnx = MODELS_DIR / f"cmapss_fd001_rul__{cm_name}.onnx"
    _export_gbdt_to_onnx(cm_name, cm_model, len(cm_cols), cm_onnx)
    sess_cm = _create_single_thread_session(cm_onnx)
    inp_cm = sess_cm.get_inputs()[0].name

    nat_cm = np.asarray(cm_model.predict(X_cm), dtype=np.float32).reshape(-1)
    ort_cm = np.asarray(sess_cm.run(None, {inp_cm: X_cm})[0], dtype=np.float32).reshape(-1)
    diff_cm = float(np.max(np.abs(nat_cm - ort_cm)))
    lat_nat_cm = _bench_single(lambda r: cm_model.predict(r), X_cm)
    lat_ort_cm = _bench_single(lambda r: sess_cm.run(None, {inp_cm: r}), X_cm)

    results["cmapss_fd001_rul"] = {
        "track": "cmapss_fd001_rul",
        "model_name": cm_name,
        "onnx_file": str(cm_onnx.relative_to(ROOT_DIR)),
        "onnx_size_kb": round(cm_onnx.stat().st_size / 1024.0, 2),
        "max_abs_diff_vs_native": round(diff_cm, 6),
        "parity_passed": diff_cm < 1e-3,
        "single_row_native": lat_nat_cm,
        "single_row_onnx": lat_ort_cm,
        "single_p99_speedup": round(lat_nat_cm["p99_ms"] / max(1e-6, lat_ort_cm["p99_ms"]), 2),
    }

    # 2) AI4I 2020 우승 GBDT 분류 모델 ONNX 변환
    ai_info = manifest["ai4i2020_failure"]
    ai_bundle = joblib.load(ROOT_DIR / ai_info["best_gbdt_artifact"])
    ai_name = ai_bundle["model_name"]
    ai_model = ai_bundle["model"]
    ai_cols = ai_bundle["feature_cols"]
    X_ai = pd.read_parquet(AI4I_DIR / "test.parquet")[ai_cols].to_numpy(dtype=np.float32)

    ai_onnx = MODELS_DIR / f"ai4i2020_failure__{ai_name}.onnx"
    _export_gbdt_to_onnx(ai_name, ai_model, len(ai_cols), ai_onnx)
    sess_ai = _create_single_thread_session(ai_onnx)
    inp_ai = sess_ai.get_inputs()[0].name

    nat_ai = np.asarray(ai_model.predict_proba(X_ai)[:, 1], dtype=np.float32)
    ort_ai = _extract_ort_positive_proba(sess_ai.run(None, {inp_ai: X_ai}))
    diff_ai = float(np.max(np.abs(nat_ai - ort_ai)))
    lat_nat_ai = _bench_single(lambda r: ai_model.predict_proba(r), X_ai)
    lat_ort_ai = _bench_single(lambda r: sess_ai.run(None, {inp_ai: r}), X_ai)

    results["ai4i2020_failure"] = {
        "track": "ai4i2020_failure",
        "model_name": ai_name,
        "onnx_file": str(ai_onnx.relative_to(ROOT_DIR)),
        "onnx_size_kb": round(ai_onnx.stat().st_size / 1024.0, 2),
        "max_abs_diff_vs_native": round(diff_ai, 7),
        "parity_passed": diff_ai < 1e-4,
        "single_row_native": lat_nat_ai,
        "single_row_onnx": lat_ort_ai,
        "single_p99_speedup": round(lat_nat_ai["p99_ms"] / max(1e-6, lat_ort_ai["p99_ms"]), 2),
    }

    # 3) PyTorch 1D-CNN RUL 시계열 모델 ONNX 변환
    ckpt = torch.load(ROOT_DIR / cm_info["pytorch_artifact"], map_location="cpu", weights_only=False)
    net = TemporalCNN1DNet(int(ckpt["in_channels"]), hidden=int(ckpt.get("hidden", 64)))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    te_full = pd.read_parquet(CMAPSS_DIR / "test_full.parquet")
    seq_cols = ckpt.get("seq_cols", ckpt["active_sensors"])
    X_seq, _ = build_sequence_windows(te_full, seq_cols, seq_len=int(ckpt["seq_len"]), last_only=True)
    X_seq_norm = ((X_seq - ckpt["mean"]) / ckpt["std"]).astype(np.float32)

    cnn_onnx = MODELS_DIR / "cmapss_fd001_rul__pytorch_1d_cnn.onnx"
    dummy = torch.from_numpy(X_seq_norm[:1])
    torch.onnx.export(
        net,
        dummy,
        str(cnn_onnx),
        input_names=["sensor_seq"],
        output_names=["rul_pred"],
        dynamic_axes={"sensor_seq": {0: "batch"}, "rul_pred": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    sess_cnn = _create_single_thread_session(cnn_onnx)
    with torch.no_grad():
        nat_cnn = net(torch.from_numpy(X_seq_norm)).numpy().reshape(-1)
    ort_cnn = np.asarray(sess_cnn.run(None, {"sensor_seq": X_seq_norm})[0], dtype=np.float32).reshape(-1)
    diff_cnn = float(np.max(np.abs(nat_cnn - ort_cnn)))

    def _nat_cnn_fn(r: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return net(torch.from_numpy(r)).numpy()

    lat_nat_cnn = _bench_single(_nat_cnn_fn, X_seq_norm)
    lat_ort_cnn = _bench_single(lambda r: sess_cnn.run(None, {"sensor_seq": r}), X_seq_norm)

    results["cmapss_pytorch_1d_cnn"] = {
        "track": "cmapss_pytorch_1d_cnn",
        "model_name": "pytorch_1d_cnn_rul",
        "onnx_file": str(cnn_onnx.relative_to(ROOT_DIR)),
        "onnx_size_kb": round(cnn_onnx.stat().st_size / 1024.0, 2),
        "max_abs_diff_vs_native": round(diff_cnn, 6),
        "parity_passed": diff_cnn < 1e-4,
        "single_row_native": lat_nat_cnn,
        "single_row_onnx": lat_ort_cnn,
        "single_p99_speedup": round(lat_nat_cnn["p99_ms"] / max(1e-6, lat_ort_cnn["p99_ms"]), 2),
    }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in results.items():
        print(
            f"[ONNX] {k:24s} ({v['model_name']}) | size={v['onnx_size_kb']:6.2f}KB | "
            f"diff={v['max_abs_diff_vs_native']:.2e} | p99 {v['single_row_native']['p99_ms']:.4f} -> "
            f"{v['single_row_onnx']['p99_ms']:.4f}ms ({v['single_p99_speedup']}x)"
        )


if __name__ == "__main__":
    main()
