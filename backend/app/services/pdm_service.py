"""ONNX Runtime 기반 제조 예지보전(C-MAPSS RUL, AI4I 고장 분류) 실시간 추론 서비스.

git으로 추적하지 않는 `models/*.onnx` 파일이 없는 환경(예: 신선한 CI 체크아웃)에서도
샘플 캐시 예측값 및 물리 임계치 규칙으로 안전하게 폴백합니다.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.config import (
    AI4I_ONNX_NAME,
    ARTIFACTS_DIR,
    CMAPSS_MULTI_ONNX_NAME,
    CMAPSS_ONNX_NAME,
    MODELS_DIR,
    RUL_CLIP,
    SAMPLE_ENGINES_MULTI_PATH,
    SAMPLE_ENGINES_PATH,
    SAMPLE_SCANIA_PATH,
    SCANIA_ONNX_NAME,
)


def _apply_scania_calibrator(raw_prob: float, method: str, params: dict[str, Any]) -> float:
    p = max(0.0, min(1.0, float(raw_prob)))
    eps = 1e-6
    pc = min(1.0 - eps, max(eps, p))
    if method == "platt":
        a = float(params.get("a", params.get("coef", 1.0)))
        b = float(params.get("b", params.get("intercept", 0.0)))
        z = max(-30.0, min(30.0, a * math.log(pc / (1.0 - pc)) + b))
        return float(1.0 / (1.0 + math.exp(-z)))
    if method == "beta":
        a = float(params.get("a", 1.0))
        b = float(params.get("b", 1.0))
        c = float(params.get("c", params.get("intercept", 0.0)))
        z = max(-30.0, min(30.0, a * math.log(pc) - b * math.log(1.0 - pc) + c))
        return float(1.0 / (1.0 + math.exp(-z)))
    return p


def _resolve_onnx_name(track_key: str, default_name: str) -> str:
    serving_meta = ARTIFACTS_DIR / "phase2_serving_benchmark.json"
    if serving_meta.is_file():
        try:
            data = json.loads(serving_meta.read_text(encoding="utf-8"))
            onnx_file = data.get(track_key, {}).get("onnx_file")
            if onnx_file:
                return Path(onnx_file).name
        except Exception:
            pass
    return default_name


def _create_ort_session(path: Path):
    if not path.is_file():
        return None
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    except Exception:
        return None


def _extract_positive_prob(outputs: list[Any]) -> float:
    prob_out = outputs[1] if len(outputs) > 1 else outputs[0]
    if isinstance(prob_out, list) and prob_out and isinstance(prob_out[0], dict):
        return float(prob_out[0][1])
    arr = np.asarray(prob_out, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return float(arr[0, 1])
    return float(arr.reshape(-1)[0])


class PdmService:
    """C-MAPSS RUL(FD001 + FD001~FD004 통합), AI4I 2020 및 Scania APS 고장 분류 서비스."""

    def __init__(self, models_dir: Path | None = None) -> None:
        mdir = models_dir or MODELS_DIR
        self.cmapss_onnx_name = _resolve_onnx_name("cmapss_fd001_rul", CMAPSS_ONNX_NAME)
        self.cmapss_multi_onnx_name = CMAPSS_MULTI_ONNX_NAME
        self.ai4i_onnx_name = _resolve_onnx_name("ai4i2020_failure", AI4I_ONNX_NAME)
        self.cmapss_path = mdir / self.cmapss_onnx_name
        self.cmapss_multi_path = mdir / self.cmapss_multi_onnx_name
        self.ai4i_path = mdir / self.ai4i_onnx_name
        self.cmapss_sess = _create_ort_session(self.cmapss_path)
        self.cmapss_multi_sess = _create_ort_session(self.cmapss_multi_path)
        self.ai4i_sess = _create_ort_session(self.ai4i_path)
        self.ai4i_threshold_inspect = 0.051901
        self.ai4i_threshold_stop = 0.65
        pdm_bench_path = ARTIFACTS_DIR / "phase2_pdm_benchmark.json"
        if pdm_bench_path.is_file():
            try:
                pbench = json.loads(pdm_bench_path.read_text(encoding="utf-8"))
                ai_track = pbench.get("tracks", {}).get("ai4i2020_failure", {})
                target_name = ai_track.get("best_gbdt_model")
                for m in ai_track.get("models", []):
                    if m.get("model") == target_name and m.get("threshold_cost") is not None:
                        self.ai4i_threshold_inspect = float(m["threshold_cost"])
                        break
            except Exception:
                pass

        payload = json.loads(SAMPLE_ENGINES_PATH.read_text(encoding="utf-8"))
        self.cmapss_feature_cols: list[str] = payload["feature_cols"]
        legacy_engines: list[dict[str, Any]] = [
            {**e, "subset": "FD001", "regimes": 1, "regime_id": 0, "_multi": False}
            for e in payload["engines"]
        ]

        self.cmapss_multi_feature_cols: list[str] = []
        multi_engines: list[dict[str, Any]] = []
        if SAMPLE_ENGINES_MULTI_PATH.is_file():
            multi_payload = json.loads(SAMPLE_ENGINES_MULTI_PATH.read_text(encoding="utf-8"))
            self.cmapss_multi_feature_cols = multi_payload["feature_cols"]
            multi_engines = [{**e, "_multi": True} for e in multi_payload["engines"]]

        self.engines: list[dict[str, Any]] = legacy_engines + multi_engines
        self.engine_map = {e["engine_id"]: e for e in self.engines}

        # UCI 421 Scania APS 실측 트럭 고장 예측 ONNX & 샘플 12대 로드
        self.scania_model_name = "unavailable"
        self.scania_onnx_name = SCANIA_ONNX_NAME
        self.scania_cal_method = "raw"
        self.scania_cal_params: dict[str, Any] = {}
        self.scania_threshold_cost = 0.0196
        self.scania_feature_cols: list[str] = []
        self.scania_trucks: list[dict[str, Any]] = []
        self.scania_truck_map: dict[str, dict[str, Any]] = {}
        if SAMPLE_SCANIA_PATH.is_file():
            try:
                sc_payload = json.loads(SAMPLE_SCANIA_PATH.read_text(encoding="utf-8"))
                self.scania_model_name = str(sc_payload.get("model_name", "unknown"))
                if sc_payload.get("onnx_file"):
                    self.scania_onnx_name = Path(str(sc_payload["onnx_file"])).name
                self.scania_cal_method = str(sc_payload.get("calibrator_method", "raw"))
                self.scania_cal_params = dict(sc_payload.get("calibrator_params", {}))
                self.scania_threshold_cost = float(sc_payload.get("threshold_cost", 0.0196))
                self.scania_feature_cols = list(sc_payload.get("feature_cols", []))
                self.scania_trucks = list(sc_payload.get("trucks", []))
                self.scania_truck_map = {str(t["truck_id"]): t for t in self.scania_trucks}
            except Exception:
                self.scania_trucks = []
        self.scania_sess = _create_ort_session(mdir / self.scania_onnx_name)

    def list_sample_engines(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for e in self.engines:
            rul = float(e["cached_pred_rul"])
            health = float(np.clip(rul / RUL_CLIP, 0.2, 1.0))
            out.append(
                {
                    "engine_id": e["engine_id"],
                    "unit_id": e["unit_id"],
                    "subset": e.get("subset", "FD001"),
                    "regimes": int(e.get("regimes", 1)),
                    "regime_id": int(e.get("regime_id", 0)),
                    "observed_cycle": e["observed_cycle"],
                    "true_rul": e["true_rul"],
                    "cached_pred_rul": rul,
                    "health_index": round(health, 3),
                    "risk_level": self._rul_risk_level(rul)[0],
                }
            )
        return out

    @staticmethod
    def _rul_risk_level(pred_rul: float) -> tuple[str, str]:
        if pred_rul < 30.0:
            return "교체 권고", "액추에이터 토크 출력 제한(안전 모드) 및 즉시 정비 일정 배정"
        if pred_rul < 70.0:
            return "주의", "열화 추세 모니터링 강화 및 출력 감속 운용 권장"
        return "정상", "정상 정격 토크 운용 가능"

    def predict_rul(self, engine_id: str, degradation_shift: float = 0.0) -> dict[str, Any]:
        engine = self.engine_map.get(engine_id)
        if engine is None:
            raise KeyError(f"샘플 엔진 ID를 찾을 수 없습니다: {engine_id}")

        is_multi = bool(engine.get("_multi", False))
        sess = self.cmapss_multi_sess if is_multi else self.cmapss_sess
        feat_cols = self.cmapss_multi_feature_cols if is_multi else self.cmapss_feature_cols
        onnx_name = self.cmapss_multi_onnx_name if is_multi else self.cmapss_onnx_name

        t0 = time.perf_counter()
        if sess is not None and feat_cols:
            vals = []
            for col in feat_cols:
                v = float(engine["features"][col])
                # 열화 오프셋 시뮬레이션: 초기 대비 변화량 피처만 비례 이동
                if col.endswith("_delta_init"):
                    v = v * (1.0 + degradation_shift)
                vals.append(v)
            x = np.asarray([vals], dtype=np.float32)
            inp_name = sess.get_inputs()[0].name
            out = sess.run(None, {inp_name: x})[0]
            pred_rul = float(np.clip(np.asarray(out, dtype=np.float32).reshape(-1)[0], 0.0, RUL_CLIP))
            runtime = f"ONNX Runtime ({onnx_name})"
        else:
            pred_rul = float(np.clip(engine["cached_pred_rul"] * (1.0 - 0.35 * degradation_shift), 0.0, RUL_CLIP))
            runtime = "Cached Baseline Fallback"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        health = float(np.clip(pred_rul / RUL_CLIP, 0.2, 1.0))
        risk, action = self._rul_risk_level(pred_rul)
        return {
            "engine_id": engine["engine_id"],
            "subset": str(engine.get("subset", "FD001")),
            "regimes": int(engine.get("regimes", 1)),
            "regime_id": int(engine.get("regime_id", 0)),
            "observed_cycle": int(engine["observed_cycle"]),
            "true_rul": float(engine["true_rul"]),
            "predicted_rul": round(pred_rul, 2),
            "health_index": round(health, 3),
            "risk_level": risk,
            "recommended_action": action,
            "runtime": runtime,
            "inference_latency_ms": round(latency_ms, 4),
        }

    def predict_failure(
        self,
        *,
        air_temp_k: float,
        process_temp_k: float,
        rotational_speed_rpm: float,
        torque_nm: float,
        tool_wear_min: float,
        product_type: str,
    ) -> dict[str, Any]:
        temp_diff = process_temp_k - air_temp_k
        omega = rotational_speed_rpm * (2.0 * math.pi / 60.0)
        mech_power = torque_nm * omega
        wear_torque = tool_wear_min * torque_nm
        power_to_wear = mech_power / (tool_wear_min + 1.0)

        row = np.asarray(
            [
                [
                    air_temp_k,
                    process_temp_k,
                    rotational_speed_rpm,
                    torque_nm,
                    tool_wear_min,
                    temp_diff,
                    mech_power,
                    wear_torque,
                    power_to_wear,
                    1.0 if product_type == "L" else 0.0,
                    1.0 if product_type == "M" else 0.0,
                    1.0 if product_type == "H" else 0.0,
                ]
            ],
            dtype=np.float32,
        )

        t0 = time.perf_counter()
        if self.ai4i_sess is not None:
            inp_name = self.ai4i_sess.get_inputs()[0].name
            outputs = self.ai4i_sess.run(None, {inp_name: row})
            prob = float(np.clip(_extract_positive_prob(outputs), 0.0, 1.0))
            runtime = f"ONNX Runtime ({self.ai4i_onnx_name})"
        else:
            score = 0.05
            if temp_diff < 8.6 and rotational_speed_rpm < 1380:
                score += 0.65
            if mech_power < 3500 or mech_power > 9000:
                score += 0.65
            if wear_torque > 11000:
                score += 0.60
            if tool_wear_min >= 200:
                score += 0.30
            prob = float(np.clip(score, 0.0, 0.99))
            runtime = "Physics Rule Fallback"
        latency_ms = (time.perf_counter() - t0) * 1000.0

        thr_inspect = float(self.ai4i_threshold_inspect)
        thr_stop = float(self.ai4i_threshold_stop)
        if prob >= thr_stop:
            decision = "STOP"
            risk = "즉시 정지"
        elif prob >= thr_inspect:
            decision = "INSPECT"
            risk = "점검 필요"
        else:
            decision = "NORMAL"
            risk = "정상"

        return {
            "failure_probability": round(prob, 5),
            "decision": decision,
            "risk_level": risk,
            "threshold_inspect": round(thr_inspect, 6),
            "threshold_stop": round(thr_stop, 6),
            "physics_features": {
                "temp_diff_k": round(temp_diff, 2),
                "mech_power_w": round(mech_power, 1),
                "wear_torque_product": round(wear_torque, 1),
                "power_to_wear_ratio": round(power_to_wear, 2),
            },
            "runtime": runtime,
            "inference_latency_ms": round(latency_ms, 4),
        }

    def list_scania_samples(self) -> list[dict[str, Any]]:
        return [
            {
                "truck_id": str(t["truck_id"]),
                "group_tag": str(t["group_tag"]),
                "true_label": int(t["true_label"]),
                "missing_ratio": float(t["missing_ratio"]),
                "cached_prob": float(t["cached_prob"]),
            }
            for t in self.scania_trucks
        ]

    def predict_scania(self, truck_id: str) -> dict[str, Any]:
        truck = self.scania_truck_map.get(truck_id)
        if truck is None:
            raise KeyError(f"Scania 샘플 트럭 ID를 찾을 수 없습니다: {truck_id}")

        t0 = time.perf_counter()
        if self.scania_sess is not None and self.scania_feature_cols:
            vec = np.asarray(
                [[float(truck["features"].get(c, 0.0)) for c in self.scania_feature_cols]],
                dtype=np.float32,
            )
            inp_name = self.scania_sess.get_inputs()[0].name
            outputs = self.scania_sess.run(None, {inp_name: vec})
            raw_prob = float(np.clip(_extract_positive_prob(outputs), 0.0, 1.0))
            cal_prob = _apply_scania_calibrator(raw_prob, self.scania_cal_method, self.scania_cal_params)
            runtime = f"ONNX Runtime ({self.scania_onnx_name})"
        else:
            cal_prob = float(truck["cached_prob"])
            raw_prob = cal_prob
            runtime = "Cached Baseline Fallback"
        latency_ms = (time.perf_counter() - t0) * 1000.0

        thr = float(self.scania_threshold_cost)
        if cal_prob >= max(0.35, thr * 6.0):
            decision = "STOP"
            risk = "즉시 정비"
        elif cal_prob >= thr:
            decision = "INSPECT"
            risk = "점검 권고"
        else:
            decision = "NORMAL"
            risk = "정상"

        return {
            "truck_id": str(truck["truck_id"]),
            "group_tag": str(truck["group_tag"]),
            "true_label": int(truck["true_label"]),
            "missing_ratio": float(truck["missing_ratio"]),
            "model_name": self.scania_model_name,
            "calibrator_method": self.scania_cal_method,
            "raw_probability": round(raw_prob, 5),
            "failure_probability": round(cal_prob, 5),
            "threshold_cost": round(thr, 6),
            "decision": decision,
            "risk_level": risk,
            "top_sensors": list(truck.get("top_sensors", [])),
            "runtime": runtime,
            "inference_latency_ms": round(latency_ms, 4),
        }

    def status(self) -> dict[str, Any]:
        return {
            "cmapss_onnx_loaded": self.cmapss_sess is not None,
            "cmapss_multi_onnx_loaded": self.cmapss_multi_sess is not None,
            "ai4i_onnx_loaded": self.ai4i_sess is not None,
            "scania_onnx_loaded": self.scania_sess is not None,
            "sample_engine_count": len(self.engines),
            "sample_scania_count": len(self.scania_trucks),
        }
