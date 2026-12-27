# Phase 2 제조 예지보전(PdM) 다중 모델 벤치마크 리포트

실험 이름: `factotwin-pdm-phase2` (`sqlite:///mlruns/mlflow.db`)
전체 실행 시간: `300.13초` (4 vCPU, CPU 전용)
원본 JSON:
- [`docs/artifacts/phase2_pdm_benchmark.json`](artifacts/phase2_pdm_benchmark.json)
- [`docs/artifacts/phase2_serving_benchmark.json`](artifacts/phase2_serving_benchmark.json)
- [`docs/artifacts/phase2_explain_and_drift.json`](artifacts/phase2_explain_and_drift.json)

개선 작업:
- C-MAPSS·AI4I 두 트랙 모두 LightGBM(20회), XGBoost(20회), CatBoost(10회) Optuna 탐색을 적용하고 `gbdt_blend_ensemble`(검증 지표 기준 볼록 가중 평균)을 추가했습니다.
- `pytorch_1d_cnn_rul`은 31채널 인과 시퀀스(`cycle` + 활성 센서 15 + `*_delta_init` 15), 다중 스케일 팽창 잔차 1D-CNN(`dilation=1,2`, avg+max pooling), 45에폭, 비대칭 SmoothL1(`pred > y`에 `1.15` 가중)으로 확장했습니다.
- `pytorch_mlp`는 2블록 잔차 MLP(`hidden=96`, 45에폭, `CosineAnnealingLR`, `max_pos_weight=10.0`)로 확장했습니다.

## 1. Track 1: NASA C-MAPSS FD001 잔여 수명(RUL) 회귀

조건: 학습 엔진 80대(`16,561행`), 검증 엔진 20대(`4,070행`), 테스트 공식 100대 마지막 관측 시점(`100대`), 테이블 피처 `76개` / 1D-CNN 입력 `31채널`.
선정 기준: `VAL RMSE` 최소 (ONNX 단일 모델 서빙용 `best_gbdt_model`과 앙상블 포함 `best_overall_model`을 함께 기록).

| 모델 | 계열 | VAL RMSE | TEST RMSE | TEST MAE | R2 | PHM08 점수 | 조기/지연 예측 | 학습(초) | Native p99(ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| gbdt_blend_ensemble (전체 최저) | Ensemble | 9.4729 | 11.4026 | 8.0451 | 0.9190 | 184.40 | 47 / 53 | 0.00 | 5.949 |
| catboost (단일 ONNX 선정) | GBDT | 9.5756 | 11.4209 | 8.0959 | 0.9188 | 182.58 | 45 / 55 | 37.70 | 0.424 |
| lightgbm | GBDT | 9.6487 | 11.5494 | 8.0844 | 0.9169 | 193.48 | 48 / 52 | 32.40 | 4.305 |
| xgboost | GBDT | 9.6778 | 11.9692 | 8.4308 | 0.9108 | 202.13 | 48 / 52 | 52.10 | 0.174 |
| random_forest | Bagging | 10.7112 | 12.4659 | 8.9930 | 0.9032 | 231.86 | 46 / 54 | 21.10 | 59.010 |
| pytorch_1d_cnn_rul (31ch) | DeepLearning | 11.2033 | 13.3662 | 9.5876 | 0.8887 | 233.54 | 63 / 37 | 122.30 | 1.033 |
| linear_ridge | Linear | 15.6831 | 17.2310 | 13.6869 | 0.8151 | 481.62 | 46 / 54 | 0.10 | 0.368 |

블렌드 가중치(`VAL RMSE` 기준): `lightgbm 0.35 / xgboost 0.15 / catboost 0.50`.

개선 전 vs 개선 후 비교 (`cmapss_fd001_rul`):

| 모델 | 개선 전 VAL RMSE | 개선 후 VAL RMSE | 개선 전 TEST RMSE | 개선 후 TEST RMSE | 개선 전 PHM08 | 개선 후 PHM08 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| catboost | 9.7101 | 9.5756 (-0.1345) | 11.1868 | 11.4209 (+0.2341) | 173.53 | 182.58 |
| lightgbm | 9.7786 | 9.6487 (-0.1299) | 11.4024 | 11.5494 (+0.1470) | 189.86 | 193.48 |
| xgboost | 9.8417 | 9.6778 (-0.1639) | 11.7593 | 11.9692 (+0.2099) | 200.44 | 202.13 |
| pytorch_1d_cnn_rul | 14.9162 | 11.2033 (-3.7129) | 15.6807 | 13.3662 (-2.3145) | 427.83 | 233.54 (-45.4%) |
| gbdt_blend_ensemble | 미실행 | 9.4729 | - | 11.4026 | - | 184.40 |

해석:
- `pytorch_1d_cnn_rul`은 `cycle`과 `*_delta_init` 채널, 팽창 잔차 구조, 비대칭 손실을 넣은 뒤 `TEST RMSE`가 `15.6807 -> 13.3662`, `PHM08` 점수가 `427.83 -> 233.54`(-45.4%)로 크게 줄었고 예측 분포도 `63/37` 조기 예측 중심으로 바뀌었습니다.
- GBDT 3종은 Optuna 탐색 후 모두 `VAL RMSE`가 개선됐고 앙상블(`9.4729`)이 가장 낮았으나, 검증 엔진이 20대뿐인 `FD001` 특성상 단일 `TEST RMSE`는 이전 기본 설정 `catboost`(`11.1868`) 대비 소폭 변동(`11.4026 ~ 11.4209`)이 있었습니다.

## 2. Track 2: UCI AI4I 2020 설비 고장 분류

조건: 층화 분할 `train 6,000 / val 2,000 / test 2,000` (테스트 고장 `68건`), 물리 피처 포함 `12개`. 비용 가정: 미탐(`FN`) `100`, 오탐(`FP`) `5`.
선정 기준: `VAL PR-AUC` 최대 (테스트 셋 누수 방지).

| 모델 | 계열 | VAL PR-AUC | TEST PR-AUC | ROC-AUC | Rec@1%FPR | F1 | 비용/1,000건 | 혼동행렬(TN/FP/FN/TP) | Native p99(ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| gbdt_blend_ensemble (전체 최고) | Ensemble | 0.87335 | 0.91223 | 0.99219 | 88.24% | 0.84507 | 390.0 | 1856 / 76 / 4 / 64 | 6.5833 |
| catboost (단일 ONNX 선정) | GBDT | 0.87309 | 0.91410 | 0.99229 | 88.24% | 0.84507 | 400.0 | 1812 / 120 / 2 / 66 | 0.4350 |
| xgboost | GBDT | 0.85426 | 0.87096 | 0.98855 | 86.76% | 0.81944 | 387.5 | 1817 / 115 / 2 / 66 | 0.1859 |
| lightgbm | GBDT | 0.84299 | 0.85557 | 0.98306 | 82.35% | 0.81481 | 515.0 | 1846 / 86 / 6 / 62 | 1.6775 |
| physics_rule_baseline | Rule | 0.80510 | 0.73912 | 0.96155 | 83.82% | 0.85714 | 602.5 | 1771 / 161 / 4 / 64 | 0.3913 |
| pytorch_mlp (2블록 잔차) | DeepLearning | 0.74522 | 0.79177 | 0.97596 | 73.53% | 0.74126 | 800.0 | 1792 / 140 / 9 / 59 | 0.3406 |
| logistic_regression | Linear | 0.42196 | 0.42602 | 0.92553 | 25.00% | 0.39316 | 1285.0 | 1658 / 274 / 12 / 56 | 0.5898 |
| isolation_forest | Unsupervised | 0.13900 | 0.10876 | 0.82034 | 5.88% | 0.10959 | 2022.5 | 1263 / 669 / 7 / 61 | 20.3487 |

블렌드 가중치(`VAL PR-AUC` 기준): `lightgbm 0.00 / xgboost 0.05 / catboost 0.95`.

개선 전 vs 개선 후 비교 (`ai4i2020_failure`):

| 모델 | 개선 전 VAL PR-AUC | 개선 후 VAL PR-AUC | 개선 전 TEST PR-AUC | 개선 후 TEST PR-AUC | 개선 전 비용/1,000건 | 개선 후 비용/1,000건 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| catboost | 0.82476 | 0.87309 (+0.04833) | 0.86263 | 0.91410 (+0.05147) | 497.5 | 400.0 |
| xgboost | 0.85033 | 0.85426 (+0.00393) | 0.86710 | 0.87096 (+0.00386) | 490.0 | 387.5 |
| lightgbm | 0.84938 | 0.84299 (-0.00639) | 0.89130 | 0.85557 (-0.03573) | 545.0 | 515.0 |
| pytorch_mlp | 0.69401 | 0.74522 (+0.05121) | 0.73211 | 0.79177 (+0.05966) | 770.0 | 800.0 |
| gbdt_blend_ensemble | 미실행 | 0.87335 | - | 0.91223 | - | 390.0 |

해석:
- CatBoost에 Optuna 탐색을 추가하자 `scale_pos_weight=2.11` 부근에서 `VAL PR-AUC 0.87309`, `TEST PR-AUC 0.91410`, `ROC-AUC 0.99229`, `FN=2`로 이전 우승자 `xgboost`를 넘어 단일 서빙 모델로 교체되었습니다.
- `pytorch_mlp`도 2블록 잔차 구조와 `max_pos_weight=10.0` 조정으로 `TEST PR-AUC`가 `0.73211 -> 0.79177`(+0.05966) 올랐습니다.

## 3. ONNX Runtime 서빙 지연시간 비교 (batch=1, 단일 스레드 CPU)

| 트랙 | 모델 | ONNX 크기(KB) | Native p99(ms) | ONNX p99(ms) | 가속 배수 | 최대 오차 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| cmapss_fd001_rul | catboost | 6643.20 | 0.4212 | 0.2253 | 1.87x | 1.51e-04 |
| ai4i2020_failure | catboost | 812.53 | 0.3199 | 0.0396 | 8.08x | 3.00e-07 |
| cmapss_pytorch_1d_cnn | pytorch_1d_cnn_rul | 260.39 | 1.1438 | 0.1332 | 8.59x | 2.30e-05 |

세 모델 모두 단건 추론이 `0.23ms` 이하(`ai4i` `0.0396ms`, `1D-CNN` `0.1332ms`)로 100Hz(`10ms` 예산) 제어 루프 안에 여유 있게 배치됩니다.

## 4. SHAP 기여도 및 PSI 드리프트 점검

### C-MAPSS FD001 (`catboost`, 샘플 100대)
- 상위 5개 피처: `s11_delta_init (4.52257)`, `s13_delta_init (3.93998)`, `s4_delta_init (3.71625)`, `s20_delta_init (3.56294)`, `s14_delta_init (3.37189)`.
- PSI 분포 차이: `prediction_score_psi = 0.51908 (드리프트 경보)`, 최상위 드리프트 피처는 `cycle (1.30566)`, `s13_delta_init (0.46082)`, `s8_delta_init (0.35390)`. 학습 셋은 전체 수명 주기를 담는 반면 `test_last`는 엔진당 마지막 시점 1건만 담고 있어 생기는 구조적 차이입니다.

### AI4I 2020 (`catboost`, 샘플 500건)
- 상위 5개 피처: `tool_wear_min (0.37084)`, `rotational_speed_rpm (0.34030)`, `temp_diff_k (0.23278)`, `mech_power_w (0.20543)`, `wear_torque_product (0.16187)`. 물리 유도 피처 3개가 상위 5위 안에 포함됐습니다.
- PSI: `prediction_score_psi = 0.00795 (안정)`, 최상위 피처도 `wear_torque_product (0.00978)` 이하로 전체 12개 피처가 모두 `안정`입니다.
