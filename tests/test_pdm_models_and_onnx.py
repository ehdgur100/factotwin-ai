"""Phase 2 예지보전 모델(PyTorch·ONNX 동등성·PSI) 테스트."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ml.evaluation.drift import classify_psi_status, compute_psi
from ml.training.pytorch_rul import PyTorchFailureMLP, PyTorchRulCNN

ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
ARTIFACTS_DIR = ROOT_DIR / "docs" / "artifacts"


def test_psi_drift_classification():
    rng = np.random.default_rng(11)
    a = rng.normal(0.0, 1.0, 3000)
    b = rng.normal(0.0, 1.0, 3000)
    c = rng.normal(1.5, 1.2, 3000)
    assert classify_psi_status(compute_psi(a, b)) == "안정"
    assert classify_psi_status(compute_psi(a, c)) == "드리프트 경보"

    x_bin = np.r_[np.zeros(95), np.ones(5)]
    y_bin = 1.0 - x_bin
    assert compute_psi(x_bin, y_bin) == pytest.approx(1.8 * np.log(19), abs=1e-4)


def test_ai4i_service_thresholds_match_benchmark():
    from app.services.pdm_service import PdmService

    svc = PdmService()
    out = svc.predict_failure(
        air_temp_k=300.0,
        process_temp_k=310.0,
        rotational_speed_rpm=1500.0,
        torque_nm=40.0,
        tool_wear_min=80.0,
        product_type="M",
    )
    assert out["threshold_inspect"] == pytest.approx(svc.ai4i_threshold_inspect, abs=1e-6)
    assert out["threshold_stop"] == pytest.approx(0.65, abs=1e-6)
    bench_path = ARTIFACTS_DIR / "phase2_pdm_benchmark.json"
    if bench_path.is_file():
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        ai_track = bench["tracks"]["ai4i2020_failure"]
        cb = next(m for m in ai_track["models"] if m["model"] == ai_track["best_gbdt_model"])
        assert out["threshold_inspect"] == pytest.approx(cb["threshold_cost"], abs=1e-6)


def test_pytorch_rul_cnn_and_mlp_shapes():
    rng = np.random.default_rng(42)
    X_seq = rng.normal(size=(32, 6, 15)).astype(np.float32)
    y_seq = rng.uniform(10.0, 120.0, size=(32,)).astype(np.float32)
    cnn = PyTorchRulCNN(in_channels=6, epochs=1, batch_size=16)
    cnn.fit(X_seq[:24], y_seq[:24], X_seq[24:], y_seq[24:])
    preds = cnn.predict(X_seq[24:])
    assert preds.shape == (8,)
    assert np.all((preds >= 0.0) & (preds <= 125.0))

    X_tab = rng.normal(size=(60, 8)).astype(np.float32)
    y_tab = (X_tab[:, 0] > 0.8).astype(np.int8)
    mlp = PyTorchFailureMLP(in_features=8, epochs=2, batch_size=16)
    mlp.fit(X_tab[:40], y_tab[:40], X_tab[40:], y_tab[40:])
    probs = mlp.predict_proba(X_tab[40:])
    assert probs.shape == (20,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_pdm_benchmark_artifacts_and_onnx_parity():
    bench_path = ARTIFACTS_DIR / "phase2_pdm_benchmark.json"
    serving_path = ARTIFACTS_DIR / "phase2_serving_benchmark.json"
    if not bench_path.exists():
        pytest.skip("Phase 2 벤치마크 JSON이 없습니다.")

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    assert len(bench["tracks"]["cmapss_fd001_rul"]["models"]) >= 6
    assert len(bench["tracks"]["ai4i2020_failure"]["models"]) >= 7

    if serving_path.exists():
        serving = json.loads(serving_path.read_text(encoding="utf-8"))
        for key in ("cmapss_fd001_rul", "ai4i2020_failure", "cmapss_pytorch_1d_cnn"):
            assert serving[key]["parity_passed"] is True
            assert serving[key]["max_abs_diff_vs_native"] < 1e-3
            onnx_file = ROOT_DIR / serving[key]["onnx_file"]
            if onnx_file.exists():
                import onnxruntime as ort

                sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
                assert len(sess.get_inputs()) >= 1
