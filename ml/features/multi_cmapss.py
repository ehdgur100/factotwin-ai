"""NASA C-MAPSS FD001~FD004 다중 운전조건 K-Means 군집 정규화 및 인과 피처 파이프라인.

특징:
1. 각 서브셋(FD001~FD004)별로 엔진 ID 기준 80/20 Train/Val 분리 (엔진 중복 없음).
2. 다중 운전조건 서브셋(FD002, FD004)은 Train의 (op_setting_1..3)으로만 KMeans(6) 군집을 학습해
   동일 운전조건 내부에서 센서 평균/표준편차를 정규화합니다. (단일 조건 FD001, FD003은 단일 군집 0)
3. 정규화된 센서에 대해 엔진별 과거·현재 시점만 참조하는 인과 통계(rm5, rm15, rstd15, delta_init, trend15)를 생성합니다.
4. FD002의 정규화 전/후 비교(Ablation)를 위해 `FD002_raw` 기준선 데이터도 함께 저장합니다.

실행 예시:
    .venv/bin/python -u -m ml.features.multi_cmapss
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_CMAPSS_DIR = ROOT_DIR / "data" / "raw" / "cmapss"
OUT_DIR = ROOT_DIR / "data" / "processed" / "cmapss_all"

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
MULTI_REGIME_SUBSETS = frozenset({"FD002", "FD004"})
OP_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
RUL_CLIP = 125


def _attach_rul(df: pd.DataFrame, *, is_test: bool, rul_df: pd.DataFrame | None = None) -> pd.DataFrame:
    out = df.copy()
    max_cycle = out.groupby("unit_id")["cycle"].max()
    if not is_test:
        out["rul_raw"] = out["unit_id"].map(max_cycle) - out["cycle"]
    else:
        assert rul_df is not None
        rul_map = dict(zip(rul_df["unit_id"], rul_df["rul_true"]))
        out["rul_raw"] = out["unit_id"].map(max_cycle) - out["cycle"] + out["unit_id"].map(rul_map)
    out["rul"] = out["rul_raw"].clip(upper=RUL_CLIP).astype("float32")
    return out


def _fit_and_apply_regime_norm(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    *,
    multi_regime: bool,
    sensors: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    tr = tr_df.copy()
    va = va_df.copy()
    te = te_df.copy()

    if multi_regime:
        scaler = StandardScaler()
        op_tr = scaler.fit_transform(tr[OP_COLS].to_numpy(np.float64))
        op_va = scaler.transform(va[OP_COLS].to_numpy(np.float64))
        op_te = scaler.transform(te[OP_COLS].to_numpy(np.float64))
        km = KMeans(n_clusters=6, random_state=42, n_init=10)
        tr["regime"] = km.fit_predict(op_tr).astype("int8")
        va["regime"] = km.predict(op_va).astype("int8")
        te["regime"] = km.predict(op_te).astype("int8")
        n_regimes = 6
    else:
        tr["regime"] = np.int8(0)
        va["regime"] = np.int8(0)
        te["regime"] = np.int8(0)
        n_regimes = 1

    # 전역 Train 통계 (군집 표본 부족 시 폴백)
    g_mean = tr[sensors].mean()
    g_std = tr[sensors].std().replace(0.0, 1.0).clip(lower=1e-4)

    stats: dict[int, tuple[pd.Series, pd.Series]] = {}
    for reg in range(n_regimes):
        sub = tr[tr["regime"] == reg]
        if len(sub) >= 5:
            m = sub[sensors].mean()
            s = sub[sensors].std().fillna(1.0).clip(lower=1e-4)
            stats[reg] = (m, s)
        else:
            stats[reg] = (g_mean, g_std)

    def _transform(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        vals = out[sensors].to_numpy(dtype=np.float64)
        reg_arr = out["regime"].to_numpy()
        norm_vals = np.empty_like(vals, dtype=np.float32)
        for reg in range(n_regimes):
            mask = reg_arr == reg
            if np.any(mask):
                m, s = stats[reg]
                norm_vals[mask] = ((vals[mask] - m.to_numpy(np.float64)) / s.to_numpy(np.float64)).astype(np.float32)
        out[sensors] = np.clip(norm_vals, -10.0, 10.0)
        return out

    return _transform(tr), _transform(va), _transform(te), n_regimes


def _compute_causal_features(
    df: pd.DataFrame,
    active_sensors: list[str],
    *,
    short_window: int = 5,
    long_window: int = 15,
) -> pd.DataFrame:
    ordered = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    feat_dict: dict[str, Any] = {}
    for col in active_sensors:
        grp = ordered.groupby("unit_id", sort=False)[col]
        rm_short = grp.transform(lambda s: s.rolling(short_window, min_periods=1).mean())
        rm_long = grp.transform(lambda s: s.rolling(long_window, min_periods=1).mean())
        rstd_long = grp.transform(lambda s: s.rolling(long_window, min_periods=1).std().fillna(0.0))
        baseline = grp.transform(
            lambda s: s.expanding(min_periods=1).mean().where(np.arange(len(s)) < 5).ffill()
        )
        feat_dict[f"{col}_rm{short_window}"] = rm_short.astype("float32")
        feat_dict[f"{col}_rm{long_window}"] = rm_long.astype("float32")
        feat_dict[f"{col}_rstd{long_window}"] = rstd_long.astype("float32")
        feat_dict[f"{col}_delta_init"] = (rm_short - baseline).astype("float32")
        feat_dict[f"{col}_trend{long_window}"] = (rm_short - rm_long).astype("float32")
    return pd.concat([ordered, pd.DataFrame(feat_dict, index=ordered.index)], axis=1)


def _select_common_active_sensors(raw_trains: dict[str, pd.DataFrame]) -> tuple[list[str], list[str]]:
    dropped: list[str] = []
    active: list[str] = []
    for col in SENSOR_COLS:
        # 4개 서브셋 모두에서 분산이 사실상 0인 상수 센서만 제거 (FD001~FD004 공통 스키마 유지)
        max_std = max(float(df[col].std()) for df in raw_trains.values())
        if max_std < 1e-5:
            dropped.append(col)
        else:
            active.append(col)
    return active, dropped


def build_all_cmapss() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_tr_split: dict[str, pd.DataFrame] = {}
    splits_raw: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[int], list[int]]] = {}

    for sub in SUBSETS:
        tr_all = pd.read_parquet(RAW_CMAPSS_DIR / f"train_{sub}.parquet")
        te_all = pd.read_parquet(RAW_CMAPSS_DIR / f"test_{sub}.parquet")
        rul_all = pd.read_parquet(RAW_CMAPSS_DIR / f"RUL_{sub}.parquet")

        units = sorted(tr_all["unit_id"].unique().tolist())
        tr_units, va_units = train_test_split(units, test_size=0.2, random_state=42)
        tr_set, va_set = set(tr_units), set(va_units)

        tr_lab = _attach_rul(tr_all, is_test=False)
        te_lab = _attach_rul(te_all, is_test=True, rul_df=rul_all)

        tr_sub = tr_lab[tr_lab["unit_id"].isin(tr_set)].reset_index(drop=True)
        va_sub = tr_lab[tr_lab["unit_id"].isin(va_set)].reset_index(drop=True)
        raw_tr_split[sub] = tr_sub
        splits_raw[sub] = (tr_sub, va_sub, te_lab.reset_index(drop=True), sorted(tr_units), sorted(va_units))

    active_sensors, dropped_sensors = _select_common_active_sensors(raw_tr_split)
    feature_cols = ["cycle", "regime"] + active_sensors
    for col in active_sensors:
        feature_cols.extend([f"{col}_rm5", f"{col}_rm15", f"{col}_rstd15", f"{col}_delta_init", f"{col}_trend15"])
    subset_oh_cols = [f"is_{s}" for s in SUBSETS]
    unified_feature_cols = feature_cols + subset_oh_cols

    all_tr_parts: list[pd.DataFrame] = []
    all_va_parts: list[pd.DataFrame] = []
    all_te_full_parts: list[pd.DataFrame] = []
    all_te_last_parts: list[pd.DataFrame] = []
    subset_summary: dict[str, Any] = {}

    for sub in SUBSETS:
        tr_sub, va_sub, te_sub, tr_units, va_units = splits_raw[sub]
        multi = sub in MULTI_REGIME_SUBSETS

        # FD002 정규화 전(raw) 기준선 별도 저장 (Ablation 비교용)
        if sub == "FD002":
            raw_dir = OUT_DIR / "FD002_raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            tr_r = tr_sub.copy()
            va_r = va_sub.copy()
            te_r = te_sub.copy()
            for df_r in (tr_r, va_r, te_r):
                df_r["regime"] = np.int8(0)
            tr_r = _compute_causal_features(tr_r, active_sensors)
            va_r = _compute_causal_features(va_r, active_sensors)
            te_r = _compute_causal_features(te_r, active_sensors)
            te_r_last = te_r.sort_values(["unit_id", "cycle"]).groupby("unit_id", as_index=False).tail(1).sort_values("unit_id").reset_index(drop=True)
            tr_r.to_parquet(raw_dir / "train.parquet", index=False)
            va_r.to_parquet(raw_dir / "val.parquet", index=False)
            te_r.to_parquet(raw_dir / "test_full.parquet", index=False)
            te_r_last.to_parquet(raw_dir / "test_last.parquet", index=False)

        tr_n, va_n, te_n, n_regimes = _fit_and_apply_regime_norm(
            tr_sub, va_sub, te_sub, multi_regime=multi, sensors=active_sensors
        )
        tr_f = _compute_causal_features(tr_n, active_sensors)
        va_f = _compute_causal_features(va_n, active_sensors)
        te_f = _compute_causal_features(te_n, active_sensors)

        for df_f in (tr_f, va_f, te_f):
            df_f["subset"] = sub
            df_f["global_unit_id"] = sub + "_" + df_f["unit_id"].astype(str)
            for s_name in SUBSETS:
                df_f[f"is_{s_name}"] = np.float32(1.0 if s_name == sub else 0.0)
            arr = df_f[unified_feature_cols].to_numpy(np.float64)
            assert np.isfinite(arr).all(), f"{sub} NaN/Inf 발생"

        te_last = (
            te_f.sort_values(["unit_id", "cycle"])
            .groupby("unit_id", as_index=False)
            .tail(1)
            .sort_values("unit_id")
            .reset_index(drop=True)
        )

        sub_dir = OUT_DIR / sub
        sub_dir.mkdir(parents=True, exist_ok=True)
        tr_f.to_parquet(sub_dir / "train.parquet", index=False)
        va_f.to_parquet(sub_dir / "val.parquet", index=False)
        te_f.to_parquet(sub_dir / "test_full.parquet", index=False)
        te_last.to_parquet(sub_dir / "test_last.parquet", index=False)

        all_tr_parts.append(tr_f)
        all_va_parts.append(va_f)
        all_te_full_parts.append(te_f)
        all_te_last_parts.append(te_last)

        subset_summary[sub] = {
            "regimes": n_regimes,
            "train_rows": int(len(tr_f)),
            "train_engines": len(tr_units),
            "val_rows": int(len(va_f)),
            "val_engines": len(va_units),
            "test_last_engines": int(len(te_last)),
            "train_units": tr_units,
            "val_units": va_units,
        }
        print(
            f"  - {sub}: regimes={n_regimes} | train={len(tr_f):,} ({len(tr_units)} eng) | "
            f"val={len(va_f):,} ({len(va_units)} eng) | test_last={len(te_last)}"
        )

    uni_dir = OUT_DIR / "ALL"
    uni_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(all_tr_parts, ignore_index=True).to_parquet(uni_dir / "train.parquet", index=False)
    pd.concat(all_va_parts, ignore_index=True).to_parquet(uni_dir / "val.parquet", index=False)
    pd.concat(all_te_full_parts, ignore_index=True).to_parquet(uni_dir / "test_full.parquet", index=False)
    pd.concat(all_te_last_parts, ignore_index=True).to_parquet(uni_dir / "test_last.parquet", index=False)

    meta = {
        "subsets": list(SUBSETS),
        "rul_clip": RUL_CLIP,
        "dropped_constant_sensors": dropped_sensors,
        "active_sensors": active_sensors,
        "feature_cols": feature_cols,
        "unified_feature_cols": unified_feature_cols,
        "subset_summary": subset_summary,
        "unified_counts": {
            "train_rows": int(sum(len(x) for x in all_tr_parts)),
            "val_rows": int(sum(len(x) for x in all_va_parts)),
            "test_last_engines": int(sum(len(x) for x in all_te_last_parts)),
        },
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[완료] C-MAPSS FD001~FD004 파이프라인: "
        f"active_sensors={len(active_sensors)} (dropped={dropped_sensors}), "
        f"features={len(unified_feature_cols)}, train={meta['unified_counts']['train_rows']:,}, "
        f"val={meta['unified_counts']['val_rows']:,}, test_last={meta['unified_counts']['test_last_engines']}"
    )
    return meta


if __name__ == "__main__":
    build_all_cmapss()
