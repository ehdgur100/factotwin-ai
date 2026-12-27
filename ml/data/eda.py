"""NASA C-MAPSS 및 UCI AI4I 2020 비교 EDA와 데이터 누수 점검 스크립트.

산출물:
    docs/artifacts/phase1_eda_metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
CMAPSS_RAW_DIR = RAW_DIR / "cmapss"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase1_eda_metrics.json"

SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]


def audit_cmapss() -> dict[str, Any]:
    subsets_summary: dict[str, Any] = {}
    for sub in ("FD001", "FD002", "FD003", "FD004"):
        tr = pd.read_parquet(CMAPSS_RAW_DIR / f"train_{sub}.parquet")
        te = pd.read_parquet(CMAPSS_RAW_DIR / f"test_{sub}.parquet")
        rul = pd.read_parquet(CMAPSS_RAW_DIR / f"RUL_{sub}.parquet")
        tr_life = tr.groupby("unit_id")["cycle"].max()
        te_len = te.groupby("unit_id")["cycle"].max()
        subsets_summary[sub] = {
            "train_rows": int(len(tr)),
            "train_engines": int(tr["unit_id"].nunique()),
            "test_rows": int(len(te)),
            "test_engines": int(te["unit_id"].nunique()),
            "train_life_min": int(tr_life.min()),
            "train_life_median": float(tr_life.median()),
            "train_life_max": int(tr_life.max()),
            "test_obs_cycle_min": int(te_len.min()),
            "test_obs_cycle_max": int(te_len.max()),
            "test_rul_min": int(rul["rul_true"].min()),
            "test_rul_median": float(rul["rul_true"].median()),
            "test_rul_max": int(rul["rul_true"].max()),
        }

    # FD001 상세 센서 점검 (상수/준상수 센서 및 RUL 단조 상관성)
    fd1 = pd.read_parquet(CMAPSS_RAW_DIR / "train_FD001.parquet")
    max_cycle = fd1.groupby("unit_id")["cycle"].transform("max")
    fd1["rul"] = max_cycle - fd1["cycle"]
    fd1["rul_clipped_125"] = fd1["rul"].clip(upper=125)

    constant_sensors: list[str] = []
    near_constant_sensors: list[str] = []
    sensor_corrs: list[dict[str, Any]] = []

    for col in SENSOR_COLS + OP_COLS:
        std_val = float(fd1[col].std())
        n_unique = int(fd1[col].nunique())
        if col in SENSOR_COLS:
            if std_val < 1e-6 or n_unique <= 1:
                constant_sensors.append(col)
                corr = 0.0
            else:
                if std_val < 1e-3 or n_unique <= 2:
                    near_constant_sensors.append(col)
                corr = float(fd1[col].corr(fd1["rul_clipped_125"], method="spearman"))
            sensor_corrs.append(
                {
                    "sensor": col,
                    "std": round(std_val, 6),
                    "nunique": n_unique,
                    "spearman_corr_rul125": round(corr, 4),
                }
            )

    sensor_corrs_sorted = sorted(
        sensor_corrs, key=lambda x: abs(x["spearman_corr_rul125"]), reverse=True
    )

    # 무작위 행 분할 vs 엔진 ID 분리 분할 누수 비교
    idx_all = np.arange(len(fd1))
    tr_idx, va_idx = train_test_split(idx_all, test_size=0.2, random_state=42)
    rand_tr_units = set(fd1.iloc[tr_idx]["unit_id"].unique())
    rand_va_units = set(fd1.iloc[va_idx]["unit_id"].unique())
    overlap_units = len(rand_tr_units & rand_va_units)

    # 같은 엔진의 인접 사이클이 섞이면 단순 최근접 이웃 수준으로도 오차가 비정상적으로 낮아짐
    return {
        "subsets": subsets_summary,
        "fd001_audit": {
            "constant_sensors": constant_sensors,
            "near_constant_sensors": near_constant_sensors,
            "active_sensor_count": len(SENSOR_COLS) - len(constant_sensors),
            "top_correlated_sensors": sensor_corrs_sorted[:10],
            "all_sensors": sensor_corrs_sorted,
            "random_split_engine_overlap": int(overlap_units),
            "total_train_engines": int(fd1["unit_id"].nunique()),
        },
    }


def audit_ai4i2020() -> dict[str, Any]:
    df = pd.read_parquet(RAW_DIR / "ai4i2020.parquet")
    target = df["Machine failure"].astype(int)
    failure_modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    mode_counts = {m: int(df[m].sum()) for m in failure_modes}

    # 사후 고장 유형 플래그를 넣었을 때의 타겟 누수 진단
    any_mode_union = (df[["TWF", "HDF", "PWF", "OSF"]].sum(axis=1) > 0).astype(int)
    leak_roc_auc = float(roc_auc_score(target, any_mode_union))
    leak_recall = float(((any_mode_union == 1) & (target == 1)).sum() / max(1, target.sum()))
    rnf_only_cases = int(((df["RNF"] == 1) & (target == 0)).sum())

    # 물리 유도 피처와 고장 여부 상관성
    temp_diff_k = df["Process temperature [K]"] - df["Air temperature [K]"]
    mech_power_w = df["Torque [Nm]"] * (df["Rotational speed [rpm]"] * 2.0 * np.pi / 60.0)
    wear_torque = df["Tool wear [min]"] * df["Torque [Nm]"]

    phys_aucs = {
        "tool_wear_min": round(float(roc_auc_score(target, df["Tool wear [min]"])), 4),
        "torque_nm": round(float(roc_auc_score(target, df["Torque [Nm]"])), 4),
        "temp_diff_k_inv": round(float(roc_auc_score(target, -temp_diff_k)), 4),
        "mech_power_w": round(float(roc_auc_score(target, mech_power_w)), 4),
        "wear_torque_product": round(float(roc_auc_score(target, wear_torque)), 4),
    }

    type_rates = {
        str(k): {
            "count": int(len(g)),
            "failures": int(g["Machine failure"].sum()),
            "failure_rate": round(float(g["Machine failure"].mean()), 5),
        }
        for k, g in df.groupby("Type")
    }

    return {
        "rows": int(len(df)),
        "failure_count": int(target.sum()),
        "failure_rate": round(float(target.mean()), 5),
        "failure_mode_counts": mode_counts,
        "type_breakdown": type_rates,
        "leakage_audit": {
            "twf_hdf_pwf_osf_union_roc_auc": round(leak_roc_auc, 5),
            "twf_hdf_pwf_osf_union_recall": round(leak_recall, 5),
            "rnf_flagged_but_no_failure_count": rnf_only_cases,
            "excluded_columns": ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"],
        },
        "single_feature_roc_auc": phys_aucs,
        "missing_values": int(df.isna().sum().sum()),
    }


def main() -> None:
    metrics = {
        "cmapss": audit_cmapss(),
        "ai4i2020": audit_ai4i2020(),
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[완료] EDA 지표 저장: {ARTIFACT_PATH}")
    print(
        f"  - C-MAPSS FD001 상수 센서: {metrics['cmapss']['fd001_audit']['constant_sensors']}, "
        f"준상수: {metrics['cmapss']['fd001_audit']['near_constant_sensors']}, "
        f"무작위 분할 겹치는 엔진 수: {metrics['cmapss']['fd001_audit']['random_split_engine_overlap']}/"
        f"{metrics['cmapss']['fd001_audit']['total_train_engines']}"
    )
    print(
        f"  - AI4I 고장률: {metrics['ai4i2020']['failure_rate']*100:.2f}%, "
        f"누수 플래그 합집합 ROC-AUC: {metrics['ai4i2020']['leakage_audit']['twf_hdf_pwf_osf_union_roc_auc']}"
    )


if __name__ == "__main__":
    main()
