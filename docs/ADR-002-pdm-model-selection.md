# ADR-002: 예지보전(PdM) 모델 및 서빙 런타임 선정

상태: 채택·갱신 (2026-12-27, Optuna HPO 및 딥러닝 확장 반영)
근거 문서: [`docs/BENCHMARK-phase2-pdm.md`](BENCHMARK-phase2-pdm.md), [`docs/artifacts/phase2_pdm_benchmark.json`](artifacts/phase2_pdm_benchmark.json), [`docs/artifacts/phase2_serving_benchmark.json`](artifacts/phase2_serving_benchmark.json)

## 결정 요약

| 태스크 | 채택 모델 (단일 ONNX) | 전체 검증 최저/최고 | 서빙 런타임 | 근거 지표 |
| --- | --- | --- | --- | --- |
| C-MAPSS FD001 RUL 회귀 | `catboost` | `gbdt_blend_ensemble` (`VAL RMSE 9.4729`) | ONNX Runtime CPU (`0.2253ms`) | `VAL RMSE 9.7101 -> 9.5756`, `TEST RMSE 11.4209`, `PHM08 182.58`, 1.87x 가속 |
| AI4I 2020 고장 분류 | `catboost` (교체) | `gbdt_blend_ensemble` (`VAL PR 0.87335`) | ONNX Runtime CPU (`0.0396ms`) | `VAL PR 0.87309`, `TEST PR 0.91410`, `비용/1k 400.0`, `FN=2`, 8.08x 가속 |

## 검토 근거

1. C-MAPSS FD001:
   - `gbdt_blend_ensemble`(`0.35 LGB + 0.15 XGB + 0.50 CB`)이 `VAL RMSE 9.4729`로 가장 낮았으나 단일 ONNX 서빙 단순성을 위해 `catboost`(`VAL RMSE 9.5756`, `0.2253ms`)를 기본 서빙 모델로 유지합니다.
   - `pytorch_1d_cnn_rul`은 31채널 인과 시퀀스(`cycle` + 활성 센서 + `*_delta_init`)와 팽창 잔차 구조, 비대칭 손실 적용으로 `TEST RMSE 15.6807 -> 13.3662`, `PHM08 427.83 -> 233.54`(-45.4%)까지 개선됐고 ONNX `0.1332ms`(8.59x)로 가볍습니다.
2. AI4I 2020:
   - CatBoost에 Optuna 탐색(`scale_pos_weight=2.11`)을 적용하자 `VAL PR-AUC 0.82476 -> 0.87309`, `TEST PR-AUC 0.86263 -> 0.91410`, `ROC-AUC 0.99229`, `비용/1k 497.5 -> 400.0`으로 상승하며 기존 `xgboost`를 교체했습니다.
   - `pytorch_mlp`도 `TEST PR-AUC 0.73211 -> 0.79177`로 올랐지만 GBDT 대비 격차가 남아 보조 비교군으로 유지합니다.
   - `isolation_forest`(`PR-AUC 0.10876`)는 지도 학습이 가능한 공정 고장 분류에는 채택하지 않습니다.
3. 동적 서빙 로딩:
   - `backend/app/services/pdm_service.py`는 `phase2_serving_benchmark.json`에서 우승 ONNX 파일명을 동적으로 읽어오도록 변경해, 재학습 후 우승 모델이 바뀌어도 코드 수정 없이 반영됩니다.

## 후속 과제

- RTX 4060 Ti 또는 Colab GPU에서 `FD001~FD004` 결합 데이터로 `31ch` 팽창 잔차 1D-CNN/Transformer 장기 학습 후 `catboost`와 재비교 (`notebooks/train_physical_ai_gpu.ipynb`).
