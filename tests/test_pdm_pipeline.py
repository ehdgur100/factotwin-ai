"""NASA C-MAPSS 및 AI4I 2020 전처리 파이프라인 누수 방지 및 평가지표 단위 테스트."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml.evaluation.metrics import nasa_phm08_score
from ml.features.pipeline import (
    AI4I_OUT_DIR,
    CMAPSS_OUT_DIR,
    FORBIDDEN_AI4I_COLUMNS,
    compute_causal_sensor_features,
)


def test_causal_sensor_features_never_see_future_cycles():
    df = pd.DataFrame(
        {
            "unit_id": [1, 1, 1, 1],
            "cycle": [1, 2, 3, 4],
            "s11": [47.0, 47.2, 47.4, 99.9],
        }
    )
    out = compute_causal_sensor_features(df, ["s11"], short_window=2, long_window=3)
    # 3번째 행(cycle=3)은 4번째 행의 99.9를 참조하지 않아야 함
    assert out.loc[2, "s11_rm2"] == pytest.approx(47.3, rel=1e-5)
    assert out.loc[2, "s11_rm3"] == pytest.approx(47.2, rel=1e-5)
    assert out.loc[0, "s11_delta_init"] == pytest.approx(0.0, abs=1e-6)


def test_nasa_phm08_score_asymmetric_penalty():
    y_true = np.array([50.0])
    early = nasa_phm08_score(y_true, np.array([40.0]))  # d=-10
    late = nasa_phm08_score(y_true, np.array([60.0]))   # d=+10
    assert late > early > 0.0
    assert nasa_phm08_score(y_true, y_true) == pytest.approx(0.0)


def test_processed_cmapss_splits_engine_disjoint():
    meta_path = CMAPSS_OUT_DIR / "metadata.json"
    if not meta_path.exists():
        pytest.skip("C-MAPSS 전처리 산출물이 없습니다.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tr = pd.read_parquet(CMAPSS_OUT_DIR / "train.parquet")
    va = pd.read_parquet(CMAPSS_OUT_DIR / "val.parquet")
    te_last = pd.read_parquet(CMAPSS_OUT_DIR / "test_last.parquet")

    assert set(tr["unit_id"]).isdisjoint(set(va["unit_id"]))
    assert len(te_last) == 100
    assert np.isfinite(tr[meta["feature_cols"]].to_numpy(dtype=np.float64)).all()
    assert np.isfinite(va[meta["feature_cols"]].to_numpy(dtype=np.float64)).all()
    assert np.isfinite(te_last[meta["feature_cols"]].to_numpy(dtype=np.float64)).all()


def test_processed_ai4i_excludes_forbidden_columns():
    meta_path = AI4I_OUT_DIR / "metadata.json"
    if not meta_path.exists():
        pytest.skip("AI4I 전처리 산출물이 없습니다.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert not (set(meta["feature_cols"]) & FORBIDDEN_AI4I_COLUMNS)
    for split in ("train", "val", "test"):
        df = pd.read_parquet(AI4I_OUT_DIR / f"{split}.parquet")
        assert not ((set(df.columns) - {"target"}) & FORBIDDEN_AI4I_COLUMNS)
        assert np.isfinite(df[meta["feature_cols"]].to_numpy(dtype=np.float64)).all()
