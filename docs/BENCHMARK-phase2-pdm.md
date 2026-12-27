# Phase 2 제조 예지보전(PdM) 다중 모델 벤치마크 리포트

실험 이름: `factotwin-pdm-phase2` (`sqlite:///mlruns/mlflow.db`)
전체 실행 시간: `94.26초` (4 vCPU, CPU 전용)
원본 JSON:
- [`docs/artifacts/phase2_pdm_benchmark.json`](artifacts/phase2_pdm_benchmark.json)
- [`docs/artifacts/phase2_serving_benchmark.json`](artifacts/phase2_serving_benchmark.json)
- [`docs/artifacts/phase2_explain_and_drift.json`](artifacts/phase2_explain_and_drift.json)

## 1. Track 1: NASA C-MAPSS FD001 잔여 수명(RUL) 회귀

조건: 학습 엔진 80대(`16,561행`), 검증 엔진 20대(`4,070행`), 테스트 공식 100대 마지막 관측 시점(`100대`), 피처 `76개`(활성 센서 15개 + 인과적 롤링 통계).
선정 기준: `VAL RMSE` 최소.

| 모델 | 계열 | VAL RMSE | TEST RMSE | TEST MAE | R2 | PHM08 점수 | 조기/지연 예측 | 학습(초) | Native p99(ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| catboost (선정) | GBDT | 9.7101 | 11.1868 | 7.9690 | 0.9221 | 173.53 | 54 / 46 | 2.60 | 0.5419 |
| lightgbm | GBDT | 9.7786 | 11.4024 | 8.0175 | 0.9190 | 189.86 | 53 / 47 | 14.22 | 1.0054 |
| xgboost | GBDT | 9.8417 | 11.7593 | 8.2411 | 0.9139 | 200.44 | 51 / 49 | 10.07 | 0.1885 |
| random_forest | Bagging | 10.7112 | 12.4659 | 8.9930 | 0.9032 | 231.86 | 46 / 54 | 20.94 | 70.6907 |
| pytorch_1d_cnn_rul | DeepLearning | 14.9162 | 15.6807 | 12.2426 | 0.8469 | 427.83 | 44 / 56 | 27.80 | 0.3536 |
| linear_ridge | Linear | 15.6831 | 17.2310 | 13.6869 | 0.8151 | 481.62 | 46 / 54 | 0.09 | 0.3707 |

해석:
- `catboost`는 검증과 테스트 모든 지표(RMSE `11.1868`, MAE `7.9690`, R2 `0.9221`, PHM08 비대칭 점수 `173.53`)에서 가장 앞섰고 학습 시간도 `2.60초`로 짧았습니다. 또한 지연 예측(46건)보다 조기 예측(54건)이 많아 정비 안전성 측면에서 PHM08 벌점이 가장 낮았습니다.
- `pytorch_1d_cnn_rul`은 CPU에서 18에폭, 원시 활성 센서 15개만 입력해 `RMSE 15.6807`을 기록했습니다. 초기 대비 변화량(`*_delta_init`) 피처가 들어간 트리 계열 대비 학습량이 부족하므로, `FD001~FD004` 결합 데이터와 GPU 장기 학습은 `notebooks/train_physical_ai_gpu.ipynb`에서 확장하도록 분리했습니다.

## 2. Track 2: UCI AI4I 2020 설비 고장 분류

조건: 층화 분할 `train 6,000 / val 2,000 / test 2,000` (테스트 고장 `68건`), 물리 피처 포함 `12개`. 비용 가정: 미탐(`FN`) `100`, 오탐(`FP`) `5`.
선정 기준: `VAL PR-AUC` 최대 (테스트 셋 누수 방지).

| 모델 | 계열 | VAL PR-AUC | TEST PR-AUC | ROC-AUC | Rec@1%FPR | F1 | 비용/1,000건 | 혼동행렬(TN/FP/FN/TP) | Native p99(ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| xgboost (선정) | GBDT | 0.85033 | 0.86710 | 0.98648 | 88.24% | 0.81752 | 490.0 | 1796 / 136 / 3 / 65 | 0.4629 |
| lightgbm | GBDT | 0.84938 | 0.89130 | 0.98609 | 85.29% | 0.81690 | 545.0 | 1794 / 138 / 4 / 64 | 0.9457 |
| catboost | GBDT | 0.82476 | 0.86263 | 0.98629 | 82.35% | 0.80916 | 497.5 | 1793 / 139 / 3 / 65 | 0.3524 |
| physics_rule_baseline | Rule | 0.80510 | 0.73912 | 0.96155 | 83.82% | 0.85714 | 602.5 | 1771 / 161 / 4 / 64 | 0.8852 |
| pytorch_mlp | DeepLearning | 0.69401 | 0.73211 | 0.97862 | 67.65% | 0.68571 | 770.0 | 1704 / 228 / 4 / 64 | 0.2192 |
| logistic_regression | Linear | 0.42196 | 0.42602 | 0.92553 | 25.00% | 0.39316 | 1285.0 | 1658 / 274 / 12 / 56 | 0.3344 |
| isolation_forest | Unsupervised | 0.13900 | 0.10876 | 0.82034 | 5.88% | 0.10959 | 2022.5 | 1263 / 669 / 7 / 61 | 19.9173 |

해석:
- 테스트 기준 `lightgbm`이 `PR-AUC 0.89130`으로 조금 더 높았지만, 사전에 고정한 검증 기준(`VAL PR-AUC`: `xgboost 0.85033` vs `lightgbm 0.84938`)에 따라 `xgboost`를 선정했습니다. `xgboost`는 `Rec@1%FPR 88.24%`와 기대 비용(`490.0`, `FN 3건`)에서도 가장 좋은 수치를 보였습니다.
- 비지도 `isolation_forest`는 `PR-AUC 0.10876`, 비용 `2022.5`, 추론 `p99 19.9173ms`로 라벨이 있는 설비 고장 분류에서는 도메인 규칙(`0.73912`)보다도 크게 뒤졌습니다.

## 3. ONNX Runtime 서빙 지연시간 비교 (batch=1, 단일 스레드 CPU)

| 트랙 | 모델 | ONNX 크기(KB) | Native p99(ms) | ONNX p99(ms) | 가속 배수 | 최대 오차 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cmapss_fd001_rul | catboost | 2000.17 | 0.6008 | 0.0952 | 6.31x | 5.0e-05 |
| ai4i2020_failure | xgboost | 426.27 | 0.1571 | 0.0516 | 3.04x | 1.0e-07 |
| cmapss_pytorch_1d_cnn | pytorch_1d_cnn_rul | 60.69 | 0.3921 | 0.0609 | 6.44x | 3.8e-05 |

세 모델 모두 단건 추론이 `0.1ms` 이하로 줄어 100Hz(`10ms` 예산) 제어 루프 안에 여유 있게 배치할 수 있습니다.

## 4. SHAP 기여도 및 PSI 드리프트 점검

### C-MAPSS FD001 (`catboost`, 샘플 100대)
- 상위 5개 피처: `s13_delta_init (4.67593)`, `s11_delta_init (4.31529)`, `s14_delta_init (4.24091)`, `s4_delta_init (4.21449)`, `s20_delta_init (3.70635)`. 초기 5사이클 기준 변화량(`*_delta_init`)이 원시 센서 값보다 열화 진행도를 훨씬 직접적으로 설명합니다.
- PSI 분포 차이: `prediction_score_psi = 0.47564 (드리프트 경보)`, 최상위 드리프트 피처는 `cycle (1.30566)`. 학습 셋은 사이클 `1~전체 수명`을 모두 포함하지만 테스트 평가 셋(`test_last`)은 엔진당 마지막 관측 시점 1개만 담고 있어 생기는 구조적 샘플링 차이입니다.

### AI4I 2020 (`xgboost`, 샘플 500건)
- 상위 5개 피처: `rotational_speed_rpm (1.71608)`, `mech_power_w (1.70198)`, `power_to_wear_ratio (1.28926)`, `tool_wear_min (1.15323)`, `wear_torque_product (1.07629)`. 물리 유도 피처 3개가 상위 5위 안에 포함됐습니다.
- PSI: `prediction_score_psi = 0.00892 (안정)`, 전체 12개 피처 모두 `안정` (경보 0건, 주의 0건).
