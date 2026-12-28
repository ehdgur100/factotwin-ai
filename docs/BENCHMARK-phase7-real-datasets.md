# Phase 7 실측 산업 데이터 및 교차검증 리포트

FactoTwin AI의 기존 예지보전 검증(단일 분할 C-MAPSS, 합성 성격이 있는 AI4I 2020)의 한계를 보완하기 위해 세 가지를 진행했습니다.
1. NASA C-MAPSS `FD001~FD004` 및 통합 `ALL` 5-Fold `GroupKFold(unit_id)` OOF 교차검증과 정규화 TCN+어텐션 결합(`dropout=0.20, weight_decay=0.002`)
2. UCI 421 Scania APS Failure 실측 대형 트럭 공압 고장 예측 (`train 60,000 / test 16,000`, 비대칭 비용 `10*FP + 500*FN`)
3. UCI 791 MetroPT-3 실측 철도 압축공기장치 151만 시점 이상탐지·조기경보 (공식 공기 누출 4건 `F1~F4`, 계절성 드리프트 점검)

산출물 원본:
- [`docs/artifacts/phase7_cmapss_kfold_benchmark.json`](artifacts/phase7_cmapss_kfold_benchmark.json)
- [`docs/artifacts/phase7_scania_aps_benchmark.json`](artifacts/phase7_scania_aps_benchmark.json)
- [`docs/artifacts/phase7_metropt3_benchmark.json`](artifacts/phase7_metropt3_benchmark.json)

## 1. NASA C-MAPSS 5-Fold GroupKFold(unit_id) OOF 검증

기존 단일 Train/Val 분할(FD001 검증 엔진 20대)에서 나타난 VAL/TEST 오차 격차를 줄이고자 엔진 ID(`unit_id`) 기준으로 5개 폴드로 나눠 OOF와 공식 테스트셋을 비교했습니다.

| 서브셋 | 엔진 수(학습/테스트) | 선정 모델 | OOF RMSE | TEST RMSE | OOF-TEST 격차 | MAE | R2 | PHM08 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `FD001` | 100 / 100대 | `gbdt_pytorch_hybrid` | 8.5187 | 11.0894 | 2.5707 | 8.1499 | 0.9234 | 176.25 |
| `FD002` | 260 / 259대 | `gbdt_pytorch_hybrid` | 10.7578 | 10.7443 | -0.0135 | 7.4825 | 0.9374 | 516.64 |
| `FD003` | 100 / 100대 | `gbdt_blend_ensemble` | 9.0860 | 10.1972 | 1.1112 | 7.1809 | 0.9322 | 192.51 |
| `FD004` | 249 / 248대 | `gbdt_blend_ensemble` | 11.8131 | 11.6299 | -0.1832 | 7.7562 | 0.9268 | 670.04 |
| `ALL` (통합) | 160,359행 / 707대 | `gbdt_blend_ensemble` | 10.3486 | 11.0093 | 0.6607 | 7.5458 | 0.9316 | 1622.43 |

주요 변화 (Phase 5 단일 분할 대비):
- `FD001` 하이브리드: `VAL-TEST` 격차가 `3.4620`에서 `2.5707`로 줄었고, `TEST RMSE` `11.6586 -> 11.0894`, `PHM08` `236.68 -> 176.25`(-25.5%)로 개선됐습니다. 단독 `pytorch_1d_cnn_rul`도 `PHM08 289.77 -> 238.87`로 낮아졌습니다.
- `FD002` 하이브리드(`0.25 LGB + 0.10 XGB + 0.65 CB` 블렌드와 TCN 결합): `OOF RMSE 10.7578`, `TEST RMSE 10.7443`(`R2 0.9374`, `PHM08 516.64`)으로 OOF와 테스트 오차가 거의 일치했습니다.
- `FD003` 블렌드(`0.15 LGB + 0.85 CB`): `TEST RMSE 10.3033 -> 10.1972`, `PHM08 198.72 -> 192.51`.
- `FD004` 블렌드(`0.25 LGB + 0.25 XGB + 0.50 CB`): `TEST RMSE 11.8859 -> 11.6299`, `PHM08 711.61 -> 670.04`.
- `ALL` 통합 블렌드(`0.25 LGB + 0.10 XGB + 0.65 CB`): `TEST RMSE 11.1538 -> 11.0093`, `PHM08 1687.84 -> 1622.43`. 서브셋별 분해 오차는 `FD001 10.9173`, `FD002 11.0200`, `FD003 10.2244`, `FD004 11.3353`입니다.
- 통합 단일 서빙 모델 `models/cmapss_all__catboost.onnx`: 크기 `9,884.12 KB`, Native 대비 최대 오차 `0.000193`, 단건 추론 `p50 0.1588ms` / `p99 0.2566ms`.

## 2. UCI 421 Scania APS Failure 실측 대형 트럭 고장 예측

- 규모: 학습 `60,000`대(고장 `1,000`대, `1.67%`) vs 공식 테스트 `16,000`대(고장 `375`대, `2.34%`). 테스트셋 고장 비율이 더 높아 실제 분포 이동이 포함됩니다.
- 결측 및 전처리: 원본 170개 센서 평균 결측률 학습 `8.33%` / 테스트 `8.41%` (50% 초과 결측 컬럼 8개). 상수 컬럼 `cd_000` 제거 후 169개 센서에 결측률 피처와 7개 히스토그램 센서 그룹(`ag, ay, az, ba, cn, cs, ee`) 요약 통계를 추가했습니다. 선형 모델(`LogisticRegression`)과 `PyTorch` 잔차 MLP에는 큰 꼬리 분포 완화를 위해 `signed log1p` 변환을 적용했습니다.
- 공식 비대칭 비용: `scania_cost = 10 * FP + 500 * FN` (고장 미탐이 불필요 점검의 50배, 이론상 베이즈 임계값 `10/510 = 0.0196`).
- 5-Fold `StratifiedKFold` OOF 비교 및 단조 확률 보정(`raw/platt/beta` 중 선택):

| 모델 | 보정 | OOF PR-AUC | TEST PR-AUC | ROC-AUC | Brier (원본 -> 보정) | ECE (원본 -> 보정) | Scania 비용 | Bayes 임계 비용 | FN / FP |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- |
| `logistic_regression` | `beta` | 0.76660 | 0.82790 | 0.98931 | 0.02514 -> 0.00873 | 0.04666 -> 0.00418 | 15,280 | 14,440 | 18 / 628 |
| `pytorch_tabular_resnet` | `beta` | 0.80662 | 0.87626 | 0.98960 | 0.00893 -> 0.00715 | 0.00866 -> 0.00380 | 14,160 | 13,390 | 17 / 566 |
| `catboost` | `beta` | 0.88175 | 0.92589 | 0.99699 | 0.00537 -> 0.00514 | 0.00313 -> 0.00167 | 9,870 | 9,870 | 11 / 437 |
| `xgboost` | `beta` | 0.89563 | 0.93215 | 0.99685 | 0.00510 -> 0.00491 | 0.00333 -> 0.00210 | 9,600 | 9,400 | 11 / 410 |
| `lightgbm` (단일 ONNX) | `beta` | 0.89861 | 0.93326 | 0.99666 | 0.00506 -> 0.00480 | 0.00366 -> 0.00202 | 10,470 | 10,370 | 14 / 347 |
| `calibrated_gbdt_pt_blend` | `ensemble` | 0.89958 | 0.93440 | 0.99710 | 0.00481 | 0.00213 | 9,930 | 9,990 | 14 / 293 |

앙상블 가중치는 `lightgbm 0.45 + xgboost 0.30 + catboost 0.25 + pytorch 0.0`입니다. 전 모델에서 `beta` 보정이 Brier와 ECE를 동시에 낮췄고, `xgboost`와 `lightgbm`의 경우 이론적 베이즈 임계값(`0.0196`) 적용 비용(`9,400`, `10,370`)이 OOF 격자 탐색 임계값보다도 낮아 확률 보정이 비용 의사결정에 잘 연결됨을 확인했습니다.

- 전역 TreeSHAP 상위 5개 센서: `aa_000 (0.37279)`, `cb_000 (0.26498)`, `bs_000 (0.21568)`, `ay_006 (0.16215)`, `cs_hist_max_ratio (0.15615)`. 추가한 히스토그램 요약 피처(`cs_hist_max_ratio`)가 상위 5위 안에 들었습니다.
- ONNX 서빙 (`models/scania_aps__lightgbm.onnx`): 크기 `1,411.96 KB`, Native 대비 최대 오차 `0.0`, 단건 추론 `p50 0.0381ms` / `p99 0.0801ms`. 대시보드 `PdmView`에서 공식 테스트 트럭 12대(`backend/app/data/sample_scania_trucks.json`)의 실시간 ONNX 진단과 트럭별 TreeSHAP 상위 5개 센서를 확인할 수 있습니다.

## 3. UCI 791 MetroPT-3 실측 압축공기장치(APU) 151만 시점

- 규모: 원시 `1,516,948`행(15개 센서, 2020-02-01 ~ 2020-09-01, 결측 0건) -> 인과적 5분 창 `50,782`행 (10분 초과 단절 구간에서 변화량 초기화). 고장 창 `996`개, 2시간 조기경보 창 `1,092`개.
- 계절성 드리프트 점검 (2월 겨울 vs 7~8월 여름 PSI):
  - `Oil_temperature`: `4.5416`
  - `Motor_current`: `1.7829`
  - `TP2`: `0.0481`
  여름철 외기 온도 상승으로 `Oil_temperature` 분포가 크게 이동했습니다.

### 과제 1: 비지도 정상 학습 (2~3월 정상 학습 -> 4/1~15 정상 99.5% 분위 임계값 -> F1~F4 평가, point adjustment 미사용)

| 모델 | 탐지 사건 | 평균 선행(분) | PR-AUC | ROC-AUC | 오탐 구간/일 |
| --- | --- | ---: | ---: | ---: | ---: |
| `isolation_forest` | 4 / 4 | -41.2 | 0.37155 | 0.97553 | 1.387 |
| `pytorch_autoencoder` | 4 / 4 | -471.2 | 0.07398 | 0.82289 | 9.862 |

참고: 평균 선행(분)은 `고장 시작 시각 - 최초 탐지 시각`으로 계산하므로 음수(`-41.2분`)는 고장 발생 전 사전 예지가 아니라 공기 누출 시작 후 평균 `41.2분` 만에 이상을 감지했다는 뜻입니다.

### 과제 2: 시간순 지도학습 조기경보 (Train `F1, F2` / Val `F3` / Test `F4`, 2시간 엠바고)

| 설정 | 모델 | VAL PR-AUC | F4 탐지 | TEST F4 PR-AUC | 오탐 구간/일 |
| --- | --- | ---: | --- | ---: | ---: |
| `Oil_temperature` 레벨 제외 | `lightgbm` | 0.6328 | 0 / 1 | 0.0093 | 1.586 |
| `Oil_temperature` 레벨 제외 | `xgboost` (ONNX) | 0.8786 | 0 / 1 | 0.0053 | 0.627 |
| `Oil_temperature` 레벨 제외 | `catboost` | 0.7313 | 0 / 1 | 0.0060 | 0.607 |
| `Oil_temperature` 레벨 제외 | `pytorch_1d_tcn` | 0.9130 | 0 / 1 | 0.0253 | 0.353 |
| `Oil_temperature` 레벨 포함 | `lightgbm` | 0.6945 | 0 / 1 | 0.0112 | 0.529 |
| `Oil_temperature` 레벨 포함 | `xgboost` | 0.8891 | 0 / 1 | 0.0053 | 0.725 |
| `Oil_temperature` 레벨 포함 | `catboost` | 0.9112 | 0 / 1 | 0.0293 | 0.215 |

원인 분석 (원시 센서 평균 비교):
- `F1` (8,657행): `DV_pressure=1.88`, `Oil_temperature=74.13`
- `F2` (2,360행): `DV_pressure=1.92`, `Oil_temperature=75.87`
- `F3` (17,315행): `DV_pressure=2.02`, `Oil_temperature=75.52`
- `F4` (1,622행): `DV_pressure=-0.01`, `Oil_temperature=83.91` (7~8월 기저율 `0.00529`)

`F1~F3`는 `DV_pressure`가 약 `1.9~2.0 bar`로 치솟는 같은 유형의 공기 누출이지만, `F4`는 `DV_pressure`가 `-0.01 bar`이고 여름철 유온이 `83.91`까지 올라간 다른 양상의 고장입니다. 따라서 고장 사례 2건(`F1, F2`)만 본 지도학습 모델은 같은 유형인 `F3`에서는 높은 `VAL PR-AUC(0.63~0.91)`를 보였지만 새로운 유형인 `F4`를 놓쳤습니다. 반면 정상 운전만 학습하고 유온 레벨을 제외한 `IsolationForest`는 `F1~F4` 4건을 모두 탐지(`ROC-AUC 0.97553`, `PR-AUC 0.37155`, 하루 오탐 구간 `1.387`개)했습니다. 지도학습 우승 단일 모델 `models/metropt3__xgboost.onnx`는 크기 `3.99 KB`, 최대 오차 `0.0`, 단건 `p50 0.0065ms` / `p99 0.0151ms`를 기록했습니다.
