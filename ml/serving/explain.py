"""SHAP 전역 기여도·사례 설명 및 Train vs Test PSI 드리프트 분석 스크립트."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from ml.evaluation.drift import audit_dataset_drift

ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"
CMAPSS_DIR = ROOT_DIR / "data" / "processed" / "cmapss_fd001"
AI4I_DIR = ROOT_DIR / "data" / "processed" / "ai4i2020"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase2_explain_and_drift.json"


def _shap_values_2d(explainer: shap.TreeExplainer, X: pd.DataFrame) -> np.ndarray:
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[-1]
    arr = np.asarray(sv, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    return arr


def main() -> None:
    manifest = json.loads((MODELS_DIR / "registry_manifest.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {}

    # 1) C-MAPSS FD001 RUL
    cm_info = manifest["cmapss_fd001_rul"]
    cm_bundle = joblib.load(ROOT_DIR / cm_info["best_gbdt_artifact"])
    cm_model = cm_bundle["model"]
    cm_cols: list[str] = cm_bundle["feature_cols"]
    cm_tr = pd.read_parquet(CMAPSS_DIR / "train.parquet")
    cm_te = pd.read_parquet(CMAPSS_DIR / "test_last.parquet")

    cm_sample = cm_te[cm_cols].iloc[: min(100, len(cm_te))]
    cm_exp = shap.TreeExplainer(cm_model)
    cm_sv = _shap_values_2d(cm_exp, cm_sample)
    cm_mean_abs = np.mean(np.abs(cm_sv), axis=0)
    cm_order = np.argsort(cm_mean_abs)[::-1]
    cm_top10 = [
        {"feature": cm_cols[i], "mean_abs_shap": round(float(cm_mean_abs[i]), 5)}
        for i in cm_order[:10]
    ]
    cm_drift = audit_dataset_drift(
        cm_tr,
        cm_te,
        cm_cols,
        np.clip(cm_model.predict(cm_tr[cm_cols].to_numpy(np.float32)), 0.0, 125.0),
        np.clip(cm_model.predict(cm_te[cm_cols].to_numpy(np.float32)), 0.0, 125.0),
    )
    out["cmapss_fd001_rul"] = {
        "track": "cmapss_fd001_rul",
        "model_name": cm_bundle["model_name"],
        "shap_sample_rows": int(len(cm_sample)),
        "global_top_10_shap": cm_top10,
        "drift_audit": cm_drift,
    }

    # 2) AI4I 2020
    ai_info = manifest["ai4i2020_failure"]
    ai_bundle = joblib.load(ROOT_DIR / ai_info["best_gbdt_artifact"])
    ai_model = ai_bundle["model"]
    ai_cols: list[str] = ai_bundle["feature_cols"]
    ai_tr = pd.read_parquet(AI4I_DIR / "train.parquet")
    ai_te = pd.read_parquet(AI4I_DIR / "test.parquet")

    ai_sample = ai_te[ai_cols].iloc[: min(500, len(ai_te))]
    ai_exp = shap.TreeExplainer(ai_model)
    ai_sv = _shap_values_2d(ai_exp, ai_sample)
    ai_mean_abs = np.mean(np.abs(ai_sv), axis=0)
    ai_order = np.argsort(ai_mean_abs)[::-1]
    ai_top10 = [
        {"feature": ai_cols[i], "mean_abs_shap": round(float(ai_mean_abs[i]), 5)}
        for i in ai_order[:10]
    ]
    ai_drift = audit_dataset_drift(
        ai_tr,
        ai_te,
        ai_cols,
        ai_model.predict_proba(ai_tr[ai_cols].to_numpy(np.float32))[:, 1],
        ai_model.predict_proba(ai_te[ai_cols].to_numpy(np.float32))[:, 1],
    )
    out["ai4i2020_failure"] = {
        "track": "ai4i2020_failure",
        "model_name": ai_bundle["model_name"],
        "shap_sample_rows": int(len(ai_sample)),
        "global_top_10_shap": ai_top10,
        "drift_audit": ai_drift,
    }

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[완료] SHAP·PSI 결과 저장: {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
