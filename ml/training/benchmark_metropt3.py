"""UCI 791 MetroPT-3 실측 철도 압축공기장치(APU) 151만 시점 이상탐지·조기경보 벤치마크.

핵심 검증 항목:
1. 인과적 5분 창 집계 (120초 초과 결측 공백에서 변화량 초기화, 미래 참조 금지).
2. 계절성 드리프트 점검 (2월 겨울 vs 7~8월 여름 15종 센서 PSI, Oil_temperature 레벨 제외 Ablation).
3. 과제 1 (정상 데이터만 학습하는 비지도 이상탐지):
   - Train: 2020-02-01 ~ 03-31 (정상)
   - Normal-Cal: 2020-04-01 ~ 04-15 (99.5% 분위 임계값 고정)
   - Eval: 2020-04-16 ~ 08-31 (공식 공기 누출 4건 F1~F4 평가, point adjustment 미사용)
   - 비교: IsolationForest vs PyTorch Autoencoder
4. 과제 2 (시간순 지도학습 조기경보, 2시간 엠바고):
   - Train: 2020-02-01 ~ 06-02 (F1, F2)
   - Val: 2020-06-03 ~ 06-30 (F3)
   - Test: 2020-07-01 ~ 08-31 (F4)
   - 타깃: 고장 진행 중 또는 고장 시작 2시간 전 조기경보
   - 비교: LightGBM, XGBoost, CatBoost, PyTorch 1D-TCN (+ Oil_temperature 레벨 포함/제외 Ablation)
5. 우승 단일 GBDT 모델 ONNX 변환 및 수치 동등성·p99 지연시간 검증.

실행 예시:
    .venv/bin/python -u -m ml.training.benchmark_metropt3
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
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from onnxmltools import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxFloatTensorType
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "raw" / "metropt3" / "telemetry.parquet"
MODELS_DIR = ROOT_DIR / "models"
ARTIFACT_PATH = ROOT_DIR / "docs" / "artifacts" / "phase7_metropt3_benchmark.json"

# UCI 791 공식 공기 누출 고장 구간 4건
FAILURES = [
    ("F1", pd.Timestamp("2020-04-18 00:00:00"), pd.Timestamp("2020-04-18 23:59:00")),
    ("F2", pd.Timestamp("2020-05-29 23:30:00"), pd.Timestamp("2020-05-30 06:00:00")),
    ("F3", pd.Timestamp("2020-06-05 10:00:00"), pd.Timestamp("2020-06-07 14:30:00")),
    ("F4", pd.Timestamp("2020-07-15 14:30:00"), pd.Timestamp("2020-07-15 19:00:00")),
]

ANALOG_COLS = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
DIGITAL_COLS = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]


def _compute_psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    exp = np.asarray(ref, dtype=np.float64)
    act = np.asarray(cur, dtype=np.float64)
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    exp_fin = exp[np.isfinite(exp)]
    act_fin = act[np.isfinite(act)]
    exp_miss = int(len(exp) - len(exp_fin))
    act_miss = int(len(act) - len(act_fin))
    uniq_exp = np.unique(exp_fin) if len(exp_fin) > 0 else np.array([], dtype=np.float64)
    if len(uniq_exp) == 0 and exp_miss == 0:
        return 0.0
    if len(uniq_exp) <= bins:
        r_list = [int(np.sum(exp_fin == v)) for v in uniq_exp]
        c_list = [int(np.sum(act_fin == v)) for v in uniq_exp]
        unseen = int(np.sum(~np.isin(act_fin, uniq_exp))) if len(act_fin) > 0 else 0
        if unseen > 0:
            r_list.append(0)
            c_list.append(unseen)
        if exp_miss > 0 or act_miss > 0:
            r_list.append(exp_miss)
            c_list.append(act_miss)
        if len(r_list) < 2:
            return 0.0
        r_cnt = np.asarray(r_list, dtype=np.float64)
        c_cnt = np.asarray(c_list, dtype=np.float64)
    else:
        edges = np.unique(np.quantile(exp_fin, np.linspace(0.0, 1.0, bins + 1)))
        if len(edges) < 3:
            lo, hi = float(np.min(exp_fin)), float(np.max(exp_fin))
            if hi <= lo:
                return 0.0
            edges = np.linspace(lo, hi, bins + 1)
        edges[0] = -np.inf
        edges[-1] = np.inf
        rc_h, _ = np.histogram(exp_fin, bins=edges)
        cc_h, _ = np.histogram(act_fin, bins=edges)
        r_cnt = rc_h.astype(np.float64)
        c_cnt = cc_h.astype(np.float64)
        if exp_miss > 0 or act_miss > 0:
            r_cnt = np.append(r_cnt, float(exp_miss))
            c_cnt = np.append(c_cnt, float(act_miss))
    r_p = np.clip(r_cnt / max(1.0, float(len(exp))), eps, 1.0)
    c_p = np.clip(c_cnt / max(1.0, float(len(act))), eps, 1.0)
    return float(np.sum((c_p - r_p) * np.log(c_p / r_p)))


def _build_5min_windows(df: pd.DataFrame) -> pd.DataFrame:
    """원시 151만 시점을 인과적 5분 창으로 집계하고 1시간 변화량을 계산합니다."""
    d = df.sort_values("timestamp").copy()
    d["win"] = d["timestamp"].dt.floor("5min")
    aggs: dict[str, list[str]] = {}
    for c in ANALOG_COLS:
        aggs[c] = ["mean", "std", "min", "max"]
    for c in DIGITAL_COLS:
        aggs[c] = ["mean"]
    w = d.groupby("win").agg(aggs)
    w.columns = [f"{col}_{fn}" for col, fn in w.columns]
    w = w.reset_index().rename(columns={"win": "timestamp"})
    for c in ANALOG_COLS:
        w[f"{c}_std"] = w[f"{c}_std"].fillna(0.0)
    w["tp_diff_mean"] = (w["TP3_mean"] - w["TP2_mean"]).astype(np.float32)
    w["res_drop_range"] = (w["Reservoirs_max"] - w["Reservoirs_min"]).astype(np.float32)

    # 120초(5분 창 기준 10분 초과 공백)를 넘는 단절 구간을 분리해 변화량 오염 방지
    gap_sec = w["timestamp"].diff().dt.total_seconds().fillna(0.0)
    seg_id = (gap_sec > 600.0).cumsum()
    delta_cols: dict[str, np.ndarray] = {}
    for c in ANALOG_COLS + ["tp_diff_mean"]:
        src = f"{c}_mean" if c in ANALOG_COLS else c
        rm1h = w.groupby(seg_id)[src].transform(lambda s: s.rolling(12, min_periods=1).mean())
        delta_cols[f"{c}_delta1h"] = (w[src] - rm1h).astype(np.float32).to_numpy()
    w = pd.concat([w, pd.DataFrame(delta_cols)], axis=1)

    # 공식 고장 구간 및 2시간 조기경보 라벨 부여
    ts = w["timestamp"]
    is_fail = np.zeros(len(w), dtype=np.int8)
    is_ew = np.zeros(len(w), dtype=np.int8)
    for _name, start, end in FAILURES:
        is_fail |= ((ts >= start) & (ts <= end)).to_numpy(np.int8)
        is_ew |= ((ts >= (start - pd.Timedelta(hours=2))) & (ts <= end)).to_numpy(np.int8)
    w["y_failure"] = is_fail
    w["y_early_warning"] = is_ew
    return w


def _event_metrics(
    timestamps: pd.Series,
    y_true_fail: np.ndarray,
    scores: np.ndarray,
    thr: float,
    failures_subset: list[tuple[str, pd.Timestamp, pd.Timestamp]],
) -> dict[str, Any]:
    pred = (scores >= thr).astype(np.int8)
    caught = 0
    lead_mins: list[float] = []
    for _fn, st, ed in failures_subset:
        mask = ((timestamps >= (st - pd.Timedelta(hours=2))) & (timestamps <= ed)).to_numpy()
        hits = np.where(mask & (pred == 1))[0]
        if len(hits) > 0:
            caught += 1
            first_hit_ts = timestamps.iloc[int(hits[0])]
            lead_mins.append(float((st - first_hit_ts).total_seconds() / 60.0))

    healthy_mask = y_true_fail == 0
    healthy_days = max(1e-3, float(np.sum(healthy_mask)) * 5.0 / (60.0 * 24.0))
    # 연속 알람 구간(segment) 개수를 오탐 횟수로 집계 (point adjustment 미사용)
    hp = pred.copy()
    hp[~healthy_mask] = 0
    fp_segments = int(np.sum((hp == 1) & (np.concatenate(([0], hp[:-1])) == 0)))
    return {
        "events_total": len(failures_subset),
        "events_caught": caught,
        "mean_lead_min_on_caught": round(float(np.mean(lead_mins)), 1) if lead_mins else None,
        "false_alarm_segments_per_day": round(fp_segments / healthy_days, 3),
        "pr_auc_nopa": round(float(average_precision_score(y_true_fail, scores)), 5) if y_true_fail.sum() > 0 else 0.0,
        "roc_auc_nopa": round(float(roc_auc_score(y_true_fail, scores)), 5) if len(np.unique(y_true_fail)) > 1 else 0.0,
    }


class _Autoencoder(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, 32), nn.SiLU(), nn.Linear(32, 12), nn.SiLU())
        self.dec = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, in_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dec(self.enc(x))


class _SeqTCN(nn.Module):
    def __init__(self, in_ch: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.head = nn.Linear(hidden * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        feat = torch.cat([h[:, :, -1], h.mean(dim=-1)], dim=1)
        return self.head(feat).squeeze(-1)


def _make_causal_seq(X: np.ndarray, seq_len: int = 12) -> np.ndarray:
    pad = np.repeat(X[0:1], seq_len - 1, axis=0)
    xp = np.vstack([pad, X])
    out = np.lib.stride_tricks.sliding_window_view(xp, window_shape=seq_len, axis=0)
    # (N, F, T)
    return np.ascontiguousarray(out, dtype=np.float32)


def _run_supervised_suite(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    ts_te: pd.Series,
    feat_cols: list[str],
    *,
    run_tcn: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    rows: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}
    pos_w = min(20.0, float(np.sum(y_tr == 0)) / max(1.0, float(np.sum(y_tr == 1))))

    specs = [
        (
            "lightgbm",
            LGBMClassifier(
                n_estimators=500, learning_rate=0.03, num_leaves=23, min_child_samples=35,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=6.0,
                scale_pos_weight=pos_w, random_state=42, n_jobs=4, verbose=-1,
            ),
        ),
        (
            "xgboost",
            XGBClassifier(
                n_estimators=500, learning_rate=0.03, max_depth=4, min_child_weight=8.0,
                subsample=0.8, colsample_bytree=0.7, reg_lambda=6.0, scale_pos_weight=pos_w,
                eval_metric="aucpr", early_stopping_rounds=40, tree_method="hist", n_jobs=4, random_state=42,
            ),
        ),
        (
            "catboost",
            CatBoostClassifier(
                iterations=600, learning_rate=0.04, depth=5, l2_leaf_reg=8.0,
                scale_pos_weight=pos_w, eval_metric="PRAUC", random_seed=42, verbose=False, thread_count=4,
            ),
        ),
    ]

    for name, m in specs:
        t0 = time.perf_counter()
        if name == "lightgbm":
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
        elif name == "xgboost":
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            m.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=45, verbose=False)
        sec = time.perf_counter() - t0
        vp = m.predict_proba(X_va)[:, 1]
        tp = m.predict_proba(X_te)[:, 1]
        # VAL 정상 구간 99.5 분위수로 임계값 고정 (테스트 라벨 미참조)
        thr = float(np.quantile(vp[y_va == 0], 0.995))
        val_pr = float(average_precision_score(y_va, vp))
        ev = _event_metrics(ts_te, y_te, tp, thr, [FAILURES[3]])
        fitted[name] = m
        rows.append(
            {
                "model": name,
                "val_pr_auc": round(val_pr, 5),
                "threshold_val_p995": round(thr, 5),
                "test_f4": ev,
                "train_time_sec": round(sec, 2),
            }
        )

    if run_tcn:
        t0 = time.perf_counter()
        torch.manual_seed(42)
        sc = StandardScaler()
        xtr_s = np.clip(sc.fit_transform(X_tr), -8.0, 8.0).astype(np.float32)
        xva_s = np.clip(sc.transform(X_va), -8.0, 8.0).astype(np.float32)
        xte_s = np.clip(sc.transform(X_te), -8.0, 8.0).astype(np.float32)
        S_tr = _make_causal_seq(xtr_s, 12)
        S_va = _make_causal_seq(xva_s, 12)
        S_te = _make_causal_seq(xte_s, 12)
        net = _SeqTCN(X_tr.shape[1], hidden=32)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-3)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], dtype=torch.float32))
        loader = DataLoader(TensorDataset(torch.from_numpy(S_tr), torch.from_numpy(y_tr.astype(np.float32))), batch_size=256, shuffle=True)
        best_ap = -1.0
        best_state = {k: v.clone() for k, v in net.state_dict().items()}
        for _ in range(18):
            net.train()
            for xb, yb in loader:
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(net(xb), yb)
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vp_t = torch.sigmoid(net(torch.from_numpy(S_va))).numpy()
            ap = float(average_precision_score(y_va, vp_t))
            if ap > best_ap:
                best_ap = ap
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            vp = torch.sigmoid(net(torch.from_numpy(S_va))).numpy()
            tp = torch.sigmoid(net(torch.from_numpy(S_te))).numpy()
        thr = float(np.quantile(vp[y_va == 0], 0.995))
        ev = _event_metrics(ts_te, y_te, tp, thr, [FAILURES[3]])
        rows.append(
            {
                "model": "pytorch_1d_tcn",
                "val_pr_auc": round(float(average_precision_score(y_va, vp)), 5),
                "threshold_val_p995": round(thr, 5),
                "test_f4": ev,
                "train_time_sec": round(time.perf_counter() - t0, 2),
            }
        )

    win_gbdt = max([r for r in rows if r["model"] in fitted], key=lambda r: r["val_pr_auc"])["model"]
    return rows, fitted, win_gbdt


def main() -> None:
    torch.set_num_threads(4)
    t_all = time.perf_counter()
    raw = pd.read_parquet(DATA_PATH)
    w = _build_5min_windows(raw)
    print(
        f"[집계] MetroPT-3 5분 창: {len(w):,}행 ({raw['timestamp'].min()} ~ {raw['timestamp'].max()}) | "
        f"고장 창={int(w['y_failure'].sum())}, 조기경보 창={int(w['y_early_warning'].sum())}"
    )

    # 계절성 드리프트 점검 (2월 겨울 vs 7~8월 여름)
    feb = raw[(raw["timestamp"] >= "2020-02-01") & (raw["timestamp"] < "2020-03-01")]
    sumr = raw[(raw["timestamp"] >= "2020-07-01") & (raw["timestamp"] < "2020-09-01")]
    psi_list = []
    for c in ANALOG_COLS + DIGITAL_COLS:
        val = _compute_psi(feb[c].to_numpy(np.float64), sumr[c].to_numpy(np.float64))
        psi_list.append({"sensor": c, "psi_feb_vs_summer": round(val, 4)})
    psi_list.sort(key=lambda x: x["psi_feb_vs_summer"], reverse=True)
    print(f"[드리프트] 상위 3 센서(2월 vs 7~8월 PSI): {psi_list[:3]}")

    base_feat_cols = [c for c in w.columns if c not in ("timestamp", "y_failure", "y_early_warning")]
    no_oil_level_cols = [c for c in base_feat_cols if not c.startswith("Oil_temperature_") or c.endswith("_delta1h")]

    # 과제 1: 정상 데이터만 학습하는 비지도 이상탐지 (2~3월 정상, 4/1~15 임계값, 4/16~8/31 평가)
    print("\n[과제 1] 비지도 이상탐지 (정상 2~3월 학습 -> 4/1~15 정상 임계값 -> F1~F4 평가)")
    ts = w["timestamp"]
    unsup_tr = w[(ts < "2020-04-01") & (w["y_failure"] == 0)]
    unsup_cal = w[(ts >= "2020-04-01") & (ts < "2020-04-16") & (w["y_failure"] == 0)]
    unsup_ev = w[ts >= "2020-04-16"].reset_index(drop=True)

    sc_u = StandardScaler()
    Xu_tr = np.clip(sc_u.fit_transform(unsup_tr[no_oil_level_cols].to_numpy(np.float32)), -8.0, 8.0)
    Xu_cal = np.clip(sc_u.transform(unsup_cal[no_oil_level_cols].to_numpy(np.float32)), -8.0, 8.0)
    Xu_ev = np.clip(sc_u.transform(unsup_ev[no_oil_level_cols].to_numpy(np.float32)), -8.0, 8.0)
    yu_ev = unsup_ev["y_failure"].to_numpy(np.int8)

    iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=4)
    iso.fit(Xu_tr)
    cal_iso = -iso.score_samples(Xu_cal)
    ev_iso = -iso.score_samples(Xu_ev)
    thr_iso = float(np.quantile(cal_iso, 0.995))
    iso_res = _event_metrics(unsup_ev["timestamp"], yu_ev, ev_iso, thr_iso, FAILURES)
    print(f"  - isolation_forest: caught={iso_res['events_caught']}/4 | PR={iso_res['pr_auc_nopa']:.5f} | FP/day={iso_res['false_alarm_segments_per_day']}")

    torch.manual_seed(42)
    ae = _Autoencoder(Xu_tr.shape[1])
    opt = torch.optim.AdamW(ae.parameters(), lr=2e-3, weight_decay=1e-4)
    ldr = DataLoader(TensorDataset(torch.from_numpy(Xu_tr.astype(np.float32))), batch_size=256, shuffle=True)
    for _ in range(20):
        ae.train()
        for (xb,) in ldr:
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((ae(xb) - xb) ** 2)
            loss.backward()
            opt.step()
    ae.eval()
    with torch.no_grad():
        cal_ae = torch.mean((ae(torch.from_numpy(Xu_cal.astype(np.float32))) - torch.from_numpy(Xu_cal.astype(np.float32))) ** 2, dim=1).numpy()
        ev_ae = torch.mean((ae(torch.from_numpy(Xu_ev.astype(np.float32))) - torch.from_numpy(Xu_ev.astype(np.float32))) ** 2, dim=1).numpy()
    thr_ae = float(np.quantile(cal_ae, 0.995))
    ae_res = _event_metrics(unsup_ev["timestamp"], yu_ev, ev_ae, thr_ae, FAILURES)
    print(f"  - pytorch_autoencoder: caught={ae_res['events_caught']}/4 | PR={ae_res['pr_auc_nopa']:.5f} | FP/day={ae_res['false_alarm_segments_per_day']}")

    # 과제 2: 시간순 지도학습 조기경보 (2시간 엠바고)
    print("\n[과제 2] 지도학습 조기경보 (Train F1·F2 / Val F3 / Test F4, 2시간 엠바고)")
    sup_tr = w[ts < "2020-06-02 22:00:00"]
    sup_va = w[(ts >= "2020-06-03 00:00:00") & (ts < "2020-06-30 22:00:00")]
    sup_te = w[ts >= "2020-07-01 00:00:00"].reset_index(drop=True)
    y_tr = sup_tr["y_early_warning"].to_numpy(np.int8)
    y_va = sup_va["y_early_warning"].to_numpy(np.int8)
    y_te = sup_te["y_early_warning"].to_numpy(np.int8)

    # Ablation: Oil_temperature 레벨 제외(계절성 완화) vs 포함
    rows_no_oil, fitted_no_oil, win_no_oil = _run_supervised_suite(
        sup_tr[no_oil_level_cols].to_numpy(np.float32), y_tr,
        sup_va[no_oil_level_cols].to_numpy(np.float32), y_va,
        sup_te[no_oil_level_cols].to_numpy(np.float32), y_te,
        sup_te["timestamp"], no_oil_level_cols, run_tcn=True,
    )
    rows_with_oil, _, _ = _run_supervised_suite(
        sup_tr[base_feat_cols].to_numpy(np.float32), y_tr,
        sup_va[base_feat_cols].to_numpy(np.float32), y_va,
        sup_te[base_feat_cols].to_numpy(np.float32), y_te,
        sup_te["timestamp"], base_feat_cols, run_tcn=False,
    )
    for r in rows_no_oil:
        print(f"  - [no Oil lvl] {r['model']:16s} | valPR={r['val_pr_auc']:.4f} | F4={r['test_f4']['events_caught']}/1 | tePR={r['test_f4']['pr_auc_nopa']:.4f} | FP/d={r['test_f4']['false_alarm_segments_per_day']}")
    for r in rows_with_oil:
        print(f"  - [with Oil]   {r['model']:16s} | valPR={r['val_pr_auc']:.4f} | F4={r['test_f4']['events_caught']}/1 | tePR={r['test_f4']['pr_auc_nopa']:.4f} | FP/d={r['test_f4']['false_alarm_segments_per_day']}")

    # ONNX 내보내기 (Oil 레벨 제외 우승 GBDT)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    win_model = fitted_no_oil[win_no_oil]
    onnx_path = MODELS_DIR / f"metropt3__{win_no_oil}.onnx"
    X_te_np = sup_te[no_oil_level_cols].to_numpy(np.float32)
    if win_no_oil == "catboost":
        win_model.save_model(str(onnx_path), format="onnx")
    elif win_no_oil == "xgboost":
        win_model.get_booster().feature_names = [f"f{i}" for i in range(X_te_np.shape[1])]
        om = convert_xgboost(win_model, initial_types=[("float_input", OnnxFloatTensorType([None, X_te_np.shape[1]]))])
        onnx_path.write_bytes(om.SerializeToString())
    else:
        om = convert_lightgbm(win_model, initial_types=[("float_input", OnnxFloatTensorType([None, X_te_np.shape[1]]))])
        onnx_path.write_bytes(om.SerializeToString())

    joblib.dump({"model_name": win_no_oil, "model": win_model, "feature_cols": no_oil_level_cols}, MODELS_DIR / "best_metropt3.joblib")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    nat_p = np.asarray(win_model.predict_proba(X_te_np)[:, 1], dtype=np.float32)
    ort_raw = sess.run(None, {inp: X_te_np})
    prob_out = ort_raw[1] if len(ort_raw) > 1 else ort_raw[0]
    if isinstance(prob_out, list) and prob_out and isinstance(prob_out[0], dict):
        ort_p = np.asarray([d[1] for d in prob_out], dtype=np.float32)
    else:
        arr = np.asarray(prob_out, dtype=np.float32)
        ort_p = arr[:, 1] if arr.ndim == 2 and arr.shape[1] >= 2 else arr.reshape(-1)
    max_diff = float(np.max(np.abs(nat_p - ort_p)))
    n = min(300, len(X_te_np))
    for i in range(15):
        sess.run(None, {inp: X_te_np[i % n : (i % n) + 1]})
    ms = []
    for i in range(n):
        ts0 = time.perf_counter()
        sess.run(None, {inp: X_te_np[i : i + 1]})
        ms.append((time.perf_counter() - ts0) * 1000.0)

    report = {
        "experiment": "factotwin-metropt3-real-apu",
        "dataset": {
            "source": "UCI 791 MetroPT-3 (CC BY 4.0)",
            "raw_rows": int(len(raw)),
            "window_rows_5min": int(len(w)),
            "feature_count_no_oil_level": len(no_oil_level_cols),
            "feature_count_with_oil_level": len(base_feat_cols),
            "failures": [{"id": fid, "start": str(st), "end": str(ed)} for fid, st, ed in FAILURES],
        },
        "seasonal_drift_psi": psi_list,
        "task1_unsupervised_normal_only": {
            "split": "Train 2020-02~03(정상) | Cal 04-01~15(p99.5) | Eval 04-16~08-31(F1~F4)",
            "models": [
                {"model": "isolation_forest", **iso_res},
                {"model": "pytorch_autoencoder", **ae_res},
            ],
        },
        "task2_supervised_early_warning": {
            "split": "Train 02-01~06-02(F1,F2) | Val 06-03~06-30(F3) | Test 07-01~08-31(F4) · 2h embargo",
            "selected_gbdt_model": win_no_oil,
            "without_oil_temp_level": rows_no_oil,
            "with_oil_temp_level_ablation": rows_with_oil,
        },
        "onnx_serving": {
            "model_name": win_no_oil,
            "onnx_file": str(onnx_path.relative_to(ROOT_DIR)),
            "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
            "max_abs_diff_vs_native": round(max_diff, 6),
            "parity_passed": max_diff < 1e-2,
            "single_p50_ms": round(float(np.percentile(ms, 50)), 4),
            "single_p99_ms": round(float(np.percentile(ms, 99)), 4),
        },
        "total_time_sec": round(time.perf_counter() - t_all, 2),
    }
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[완료] MetroPT-3 벤치마크 저장: {ARTIFACT_PATH} ({report['total_time_sec']}초)")


if __name__ == "__main__":
    main()
