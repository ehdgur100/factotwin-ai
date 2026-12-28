# ADR-005: Phase 7 실측 산업 데이터, 5-Fold GroupKFold 및 3D 도메인 랜덤화 채택

## 배경

Phase 5~6까지 확보한 결과에는 세 가지 검증 공백이 남아 있었습니다.
1. `C-MAPSS FD001` 단일 분할 검증 엔진이 20대에 불과해 `TCN+Attention` 하이브리드의 `VAL-TEST` 오차 격차(`3.4620`)가 컸습니다.
2. `AI4I 2020`은 물리 수식 기반의 소규모 합성 성격 데이터라 실측 결측·계절성 드리프트·극단적 비대칭 정비 비용을 반영하지 못했습니다.
3. `2D ppo_inloop_cbf`는 BC 직후 `value_net` 미학습으로 `72.7%`에 머물렀고, `3D sac3d_cbf_robust`는 위반 0건을 맞추기 위해 성공률이 `94.2% -> 86.7%`로 낮아졌습니다.

## 결정

1. C-MAPSS 5-Fold `GroupKFold(unit_id)` OOF 및 정규화 TCN
   - `TemporalCNN1DNet`의 드롭아웃을 `0.20`, `weight_decay`를 `0.002`로 올리고 5개 폴드로 교차검증합니다.
   - `FD001` 격차가 `3.4620 -> 2.5707`로 줄고 `FD002`는 `OOF 10.7578 / TEST 10.7443`(`PHM08 516.64`), `ALL` 통합 블렌드는 `TEST RMSE 11.0093`을 기록해 채택합니다.

2. UCI 421 Scania APS Failure 운영 진단 트랙 추가
   - 실측 결측(`8.33%`)과 비대칭 비용(`10*FP + 500*FN`)을 반영하는 트랙으로 추가합니다.
   - `LightGBM` 단일 ONNX(`models/scania_aps__lightgbm.onnx`, 오차 `0.0`, `p99 0.0801ms`)에 `beta` 보정을 붙여 백엔드 `PdmService`와 `PdmView`에서 공식 테스트 트럭 12대를 진단하도록 연결합니다. 앙상블(`calibrated_gbdt_pt_blend`, `TEST PR-AUC 0.93440`)과 비용 최적(`xgboost`, `9,600` / Bayes `9,400`)은 벤치마크 표에 함께 보고합니다.

3. UCI 791 MetroPT-3 운영 권고: 정상 기반 비지도 탐지를 1차 경보기로 유지
   - 실측 151만 시점 검증 결과, 2월 대비 여름철 `Oil_temperature` PSI가 `4.5416`에 달하고 고장 `F4`의 `DV_pressure` 양상이 `F1~F3`와 달랐습니다.
   - 소수 고장만 학습한 지도학습 모델(`F4` 탐지 `0/1`)만으로 경보를 운영하면 미지의 고장 유형을 놓치므로, 정상 운전만 학습하는 `IsolationForest`(`4/4` 탐지, `ROC-AUC 0.97553`, 하루 오탐 구간 `1.387`개)를 1차 이상탐지기로 두고 지도학습 ONNX(`models/metropt3__xgboost.onnx`)는 알려진 유형 분류 보조로 구분해 문서화합니다.

4. 2D Actor+Critic BC 및 3D 도메인 랜덤화 SAC(`sac3d_dr_cbf`) 채택
   - 2D `ppo_inloop_cbf`는 60에피소드 할인 수익(`G_t`, `gamma=0.985`)으로 Critic까지 함께 사전 학습해 성공률을 `72.7% -> 83.3%`(위반 `0`건, 최소 이격 `+0.0432m`)로 올렸습니다.
   - 3D `sac3d_dr_cbf`는 `CbfWrappedArm3DEnv`(`d=1.0, +1.6cm`, ±20% 질량·마찰 랜덤화)에서 40,000스텝 미세조정하고 검증 시드(`7000..7011`) 기준 보상 가드(`193.68 -> 277.25`)를 통과시켰습니다. 120 에피소드 섭동 평가에서 성공률 `100.0%`, 위반 `0`건, 최소 이격 `+0.0467m`, 최대 `p99 2.6865ms`를 기록해 3D 강건 권장 제어기로 추가합니다.

## 대안 및 트레이드오프

- `scania_aps`에서 `xgboost`가 `FN=11`(비용 `9,400`)로 비용이 가장 낮았으나, OOF PR-AUC 선정 규칙(`0.89861` vs `0.89563`)을 일관되게 적용해 `lightgbm`을 ONNX 서빙 모델로 유지했습니다.
- `MetroPT-3`에서 `pytorch_autoencoder`는 `4/4` 탐지했으나 오탐 구간이 하루 `9.862`개로 많아 `IsolationForest`(`1.387`개/일) 대비 운영 부담이 큽니다.
- `2D`에서는 `sac_dr_cbf_robust`(`98.7%`)가 여전히 `ppo_inloop_cbf`(`83.3%`)보다 높아 기본 권장 제어기로 유지합니다.
