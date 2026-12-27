"""누수 방지 제조 예지보전 피처 파이프라인 (NASA C-MAPSS FD001, UCI AI4I 2020).

원칙:
1. C-MAPSS FD001: 엔진 ID 단위 분리(Train 80대 / Val 20대 / 공식 Test 100대),
   구간별 선형 RUL 상한 클리핑(125 사이클), 학습 분할에서 표준편차가 0에 가까운 상수 센서 제거,
   엔진별 과거·현재 사이클만 참조하는 인과적 롤링 통계(window=5, 15) 및 초기 5사이클 기준 변화량 생성.
2. AI4I 2020: 사후 고장 유형 플래그(TWF, HDF, PWF, OSF, RNF)와 식별자(UDI, Product ID) 완전 제외,
   열역학·기계공학 물리 피처(온도차, 기계 출력, 마모*토크) 추가, 층화 60/20/20 분할.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
CMAPSS_RAW_DIR = RAW_DIR / "cmapss"
CMAPSS_OUT_DIR = ROOT_DIR / "data" / "processed" / "cmapss_fd001"
AI4I_OUT_DIR = ROOT_DIR / "data" / "processed" / "ai4i2020"

RUL_CLIP = 125
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
FORBIDDEN_AI4I_COLUMNS = frozenset({"UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", "Machine failure"})

AI4I_FEATURE_COLS = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "temp_diff_k",
    "mech_power_w",
    "wear_torque_product",
    "power_to_wear_ratio",
    "type_L",
    "type_M",
    "type_H",
]


def compute_causal_sensor_features(
    df: pd.DataFrame,
    active_sensors: list[str],
    *,
    short_window: int = 5,
    long_window: int = 15,
) -> pd.DataFrame:
    """엔진별 시간순(cycle) 과거·현재 값만 사용해 롤링 통계와 초기 대비 변화량을 계산합니다."""
    ordered = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    feat_dict: dict[str, Any] = {}

    for col in active_sensors:
        grp = ordered.groupby("unit_id", sort=False)[col]
        rm_short = grp.transform(lambda s: s.rolling(short_window, min_periods=1).mean())
        rm_long = grp.transform(lambda s: s.rolling(long_window, min_periods=1).mean())
        rstd_long = grp.transform(lambda s: s.rolling(long_window, min_periods=1).std().fillna(0.0))
        # 초기 5사이클 기준값도 현재 시점까지의 누적 평균으로 제한해 미래 누수를 막습니다.
        baseline = grp.transform(
            lambda s: s.expanding(min_periods=1).mean().where(np.arange(len(s)) < 5).ffill()
        )
        feat_dict[f"{col}_rm{short_window}"] = rm_short.astype("float32")
        feat_dict[f"{col}_rm{long_window}"] = rm_long.astype("float32")
        feat_dict[f"{col}_rstd{long_window}"] = rstd_long.astype("float32")
        feat_dict[f"{col}_delta_init"] = (rm_short - baseline).astype("float32")

    return pd.concat([ordered, pd.DataFrame(feat_dict, index=ordered.index)], axis=1)


def build_cmapss_fd001() -> dict[str, Any]:
    CMAPSS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr_raw = pd.read_parquet(CMAPSS_RAW_DIR / "train_FD001.parquet")
    te_raw = pd.read_parquet(CMAPSS_RAW_DIR / "test_FD001.parquet")
    rul_raw = pd.read_parquet(CMAPSS_RAW_DIR / "RUL_FD001.parquet")

    # 학습 엔진 ID 100대 -> Train 80대 / Val 20대 분리 (동일 엔진 중복 없음)
    all_units = sorted(tr_raw["unit_id"].unique().tolist())
    train_units, val_units = train_test_split(all_units, test_size=0.2, random_state=42)
    train_units_set = set(train_units)
    val_units_set = set(val_units)

    # Train 분할 기준으로만 상수 센서 판별
    tr_only_raw = tr_raw[tr_raw["unit_id"].isin(train_units_set)]
    dropped_sensors: list[str] = []
    active_sensors: list[str] = []
    for col in SENSOR_COLS:
        if float(tr_only_raw[col].std()) < 1e-6 or int(tr_only_raw[col].nunique()) <= 1:
            dropped_sensors.append(col)
        else:
            active_sensors.append(col)

    # 학습/검증 RUL 라벨 (구간 선형 상한 125)
    max_cycle_map = tr_raw.groupby("unit_id")["cycle"].max()
    tr_labeled = tr_raw.copy()
    tr_labeled["rul_raw"] = tr_labeled["unit_id"].map(max_cycle_map) - tr_labeled["cycle"]
    tr_labeled["rul"] = tr_labeled["rul_raw"].clip(upper=RUL_CLIP).astype("float32")

    # 테스트 RUL 라벨: 마지막 관측 사이클의 남은 수명이 RUL_FD001.txt
    te_max_cycle = te_raw.groupby("unit_id")["cycle"].max()
    rul_map = dict(zip(rul_raw["unit_id"], rul_raw["rul_true"]))
    te_labeled = te_raw.copy()
    te_labeled["rul_raw"] = (
        te_labeled["unit_id"].map(te_max_cycle)
        - te_labeled["cycle"]
        + te_labeled["unit_id"].map(rul_map)
    )
    te_labeled["rul"] = te_labeled["rul_raw"].clip(upper=RUL_CLIP).astype("float32")

    # 엔진 ID 단위 인과적 롤링 피처 계산
    tr_feat = compute_causal_sensor_features(tr_labeled, active_sensors)
    te_feat = compute_causal_sensor_features(te_labeled, active_sensors)

    feature_cols = ["cycle"] + active_sensors
    for col in active_sensors:
        feature_cols.extend([f"{col}_rm5", f"{col}_rm15", f"{col}_rstd15", f"{col}_delta_init"])

    train_df = tr_feat[tr_feat["unit_id"].isin(train_units_set)].reset_index(drop=True)
    val_df = tr_feat[tr_feat["unit_id"].isin(val_units_set)].reset_index(drop=True)
    test_full_df = te_feat.reset_index(drop=True)
    test_last_df = (
        te_feat.sort_values(["unit_id", "cycle"])
        .groupby("unit_id", as_index=False)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    # 결측/무한대 최종 점검
    for name, df in (
        ("train", train_df),
        ("val", val_df),
        ("test_full", test_full_df),
        ("test_last", test_last_df),
    ):
        arr = df[feature_cols].to_numpy(dtype=np.float64)
        assert np.isfinite(arr).all(), f"C-MAPSS {name}에 NaN/Inf 발생"

    train_df.to_parquet(CMAPSS_OUT_DIR / "train.parquet", index=False)
    val_df.to_parquet(CMAPSS_OUT_DIR / "val.parquet", index=False)
    test_full_df.to_parquet(CMAPSS_OUT_DIR / "test_full.parquet", index=False)
    test_last_df.to_parquet(CMAPSS_OUT_DIR / "test_last.parquet", index=False)

    meta = {
        "dataset": "NASA C-MAPSS FD001",
        "rul_clip": RUL_CLIP,
        "dropped_constant_sensors": dropped_sensors,
        "active_sensors": active_sensors,
        "feature_cols": feature_cols,
        "train_units": sorted(train_units),
        "val_units": sorted(val_units),
        "splits": {
            "train": {"rows": int(len(train_df)), "engines": int(train_df["unit_id"].nunique())},
            "val": {"rows": int(len(val_df)), "engines": int(val_df["unit_id"].nunique())},
            "test_full": {"rows": int(len(test_full_df)), "engines": int(test_full_df["unit_id"].nunique())},
            "test_last": {"rows": int(len(test_last_df)), "engines": int(test_last_df["unit_id"].nunique())},
        },
    }
    (CMAPSS_OUT_DIR / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[완료] C-MAPSS FD001 파이프라인: train={len(train_df):,}, val={len(val_df):,}, "
        f"test_last={len(test_last_df)}, features={len(feature_cols)}"
    )
    return meta


def engineer_ai4i_features(df: pd.DataFrame) -> pd.DataFrame:
    """AI4I 2020 원본 컬럼에서 누수 컬럼을 제거하고 물리 피처를 생성합니다."""
    air = df["Air temperature [K]"].astype("float32")
    proc = df["Process temperature [K]"].astype("float32")
    rpm = df["Rotational speed [rpm]"].astype("float32")
    torque = df["Torque [Nm]"].astype("float32")
    wear = df["Tool wear [min]"].astype("float32")
    prod_type = df["Type"].astype(str)

    temp_diff = proc - air
    omega = rpm * (2.0 * np.pi / 60.0)
    mech_power = torque * omega

    out = pd.DataFrame(
        {
            "air_temp_k": air,
            "process_temp_k": proc,
            "rotational_speed_rpm": rpm,
            "torque_nm": torque,
            "tool_wear_min": wear,
            "temp_diff_k": temp_diff.astype("float32"),
            "mech_power_w": mech_power.astype("float32"),
            "wear_torque_product": (wear * torque).astype("float32"),
            "power_to_wear_ratio": (mech_power / (wear + 1.0)).astype("float32"),
            "type_L": (prod_type == "L").astype("float32"),
            "type_M": (prod_type == "M").astype("float32"),
            "type_H": (prod_type == "H").astype("float32"),
        }
    )
    if "Machine failure" in df.columns:
        out["target"] = df["Machine failure"].astype("int8")
    return out


def build_ai4i2020() -> dict[str, Any]:
    AI4I_OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(RAW_DIR / "ai4i2020.parquet")
    df = engineer_ai4i_features(raw)

    arr = df[AI4I_FEATURE_COLS].to_numpy(dtype=np.float64)
    assert np.isfinite(arr).all(), "AI4I 2020 피처에 NaN/Inf 발생"

    # 층화 60 / 20 / 20 분할
    tr_df, tmp_df = train_test_split(
        df, test_size=0.4, random_state=42, stratify=df["target"]
    )
    va_df, te_df = train_test_split(
        tmp_df, test_size=0.5, random_state=42, stratify=tmp_df["target"]
    )
    tr_df = tr_df.reset_index(drop=True)
    va_df = va_df.reset_index(drop=True)
    te_df = te_df.reset_index(drop=True)

    tr_df.to_parquet(AI4I_OUT_DIR / "train.parquet", index=False)
    va_df.to_parquet(AI4I_OUT_DIR / "val.parquet", index=False)
    te_df.to_parquet(AI4I_OUT_DIR / "test.parquet", index=False)

    meta = {
        "dataset": "UCI AI4I 2020 Predictive Maintenance",
        "excluded_columns": sorted(FORBIDDEN_AI4I_COLUMNS),
        "feature_cols": AI4I_FEATURE_COLS,
        "splits": {
            "train": {"rows": int(len(tr_df)), "failure_count": int(tr_df["target"].sum())},
            "val": {"rows": int(len(va_df)), "failure_count": int(va_df["target"].sum())},
            "test": {"rows": int(len(te_df)), "failure_count": int(te_df["target"].sum())},
        },
    }
    (AI4I_OUT_DIR / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[완료] AI4I 2020 파이프라인: train={len(tr_df):,}, val={len(va_df):,}, "
        f"test={len(te_df):,}, features={len(AI4I_FEATURE_COLS)}"
    )
    return meta


def main() -> None:
    build_cmapss_fd001()
    build_ai4i2020()


if __name__ == "__main__":
    main()
