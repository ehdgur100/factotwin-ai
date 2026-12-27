# ADR-002: 예지보전(PdM) 모델 및 서빙 런타임 선정

상태: 채택 (2026-12-27)
근거 문서: [`docs/BENCHMARK-phase2-pdm.md`](BENCHMARK-phase2-pdm.md), [`docs/artifacts/phase2_pdm_benchmark.json`](artifacts/phase2_pdm_benchmark.json), [`docs/artifacts/phase2_serving_benchmark.json`](artifacts/phase2_serving_benchmark.json)

## 결정 요약

| 태스크 | 채택 모델 | 서빙 런타임 | 근거 지표 |
| --- | --- | --- | --- |
| C-MAPSS FD001 RUL 회귀 | `catboost` | ONNX Runtime CPU (`0.0952ms`) | `VAL RMSE 9.7101`, `TEST RMSE 11.1868`, `PHM08 173.53`, 6.31x 가속 |
| AI4I 2020 고장 분류 | `xgboost` | ONNX Runtime CPU (`0.0516ms`) | `VAL PR-AUC 0.85033`, `TEST PR-AUC 0.86710`, `비용/1k 490.0`, 3.04x 가속 |

## 검토 근거

1. C-MAPSS FD001:
   - `catboost`는 `lightgbm`(`VAL RMSE 9.7786`), `xgboost`(`9.8417`), `random_forest`(`10.7112`), `pytorch_1d_cnn_rul`(`14.9162`), `linear_ridge`(`15.6831`)를 검증과 테스트 모두에서 앞섰습니다.
   - SHAP 상위 10개 중 9개가 `*_delta_init` 피처였고, 학습 초기 정상 구간 대비 센서 이동량이 수명 예측의 핵심 신호로 작동했습니다.
2. AI4I 2020:
   - `xgboost`가 `VAL PR-AUC 0.85033`으로 가장 높았고, `Rec@1%FPR 88.24%`와 미탐(`FN 3건`) 기준 기대 비용 `490.0`을 기록했습니다.
   - `isolation_forest`는 `PR-AUC 0.10876`에 그쳐 정상/고장 라벨이 존재하는 공정 설비 분류에서는 채택하지 않았습니다.
3. 서빙 런타임:
   - 실시간 디지털 트윈 API와 100Hz 제어 루프 연동(`health_index` 갱신)에는 단일 행 추론이 중요하므로, Python Native 대비 `3.04배~6.44배` 빠른 단일 스레드 ONNX Runtime을 채택합니다.
   - GBDT와 PyTorch 1D-CNN 모두 수치 오차 `5.0e-05` 이하로 기준(`1e-3` / `1e-4`)을 만족했습니다.

## 후속 과제

- RTX 4060 Ti 또는 Colab GPU에서 `FD001~FD004` 결합 데이터로 1D-CNN/Transformer 장기 학습 후 `catboost`와 재비교 (`notebooks/train_physical_ai_gpu.ipynb`).
