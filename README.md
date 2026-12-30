# FactoTwin AI

제조 예지보전(NASA C-MAPSS, UCI AI4I 2020)과 MuJoCo 3D 물리 시뮬레이션 기반 로봇팔 제어 및 HOCBF 안전 필터를 하나로 연결한 프로젝트입니다. 외부 유료 API 없이 Python 3.12 환경에서 데이터 누수 점검, 모델 비교(MLflow·Optuna), ONNX Runtime 서빙, 강화학습 제어, 실시간 웹 대시보드까지 로컬에서 재현할 수 있습니다.

## 구조

```mermaid
flowchart LR
    CMAPSS["NASA C-MAPSS FD001~004<br/>5-Fold · 통합 707엔진"] --> PdMRUL["CatBoost RUL ONNX<br/>0.2566ms (p99)"]
    SCANIA["UCI Scania APS (실측)<br/>6만/1.6만대 · 결측 8.33%"] --> PdMSc["LightGBM Beta ONNX<br/>0.0801ms (p99)"]
    AI4I["UCI AI4I 2020<br/>공정 센서"] --> PdMFail["CatBoost 고장 분류 ONNX<br/>0.0396ms (p99)"]
    PdMRUL --> Health["health_index = clip(RUL/125, 0.2, 1.0)"]
    Health --> Env["MuJoCo 2D/3D 환경<br/>토크 한계·마찰·섭동 연동"]
    Env --> RL["2D/3D DR SAC 제어 정책<br/>(도메인 랜덤화 미세조정)"]
    RL --> CBF["강건·시간가변 HOCBF-QP<br/>장애물·바닥·관절 제약 보정"]
    CBF --> Act["로봇팔 인가 토크 (100Hz)<br/>3D DR 성공 100% / 위반 0건 / p99 2.687ms"]
```

```text
factotwin-ai/
├── pyproject.toml
├── ml/
│   ├── data/                   # C-MAPSS(FD001~004)·AI4I·Scania APS·MetroPT-3 수집/EDA
│   ├── features/               # 엔진 ID 분리, 군집 정규화, 인과적 롤링/물리 피처
│   ├── evaluation/             # PHM08 비대칭 점수, PR-AUC, 비용 지표, PSI 드리프트
│   ├── training/               # K-Fold, Scania/MetroPT-3 벤치마크, 61ch TCN+Attn/MLP
│   └── serving/                # ONNX 변환/속도 측정, SHAP 기여도 및 PSI 분석
├── physics/
│   ├── mjcf/                   # 2-DOF/3-DOF 로봇팔 MuJoCo 모델
│   ├── env.py, env_3d.py       # 2D/3D Gymnasium 환경 (health_index·섭동 연동)
│   ├── safety_filter*.py       # 강건·시간가변 HOCBF-QP 토크 안전 필터
│   ├── benchmark_controllers.py# 2D PD·PPO·SAC × Raw/HOCBF 평가
│   ├── benchmark_robust_and_inloop.py # Actor+Critic BC PPO·2D DR SAC 강건성
│   └── train_3d_dr_and_eval.py # 3D DR SAC 미세조정 및 120회 섭동 평가
├── notebooks/
│   └── train_physical_ai_gpu.ipynb # RTX 4060 Ti / Colab GPU 확장 학습 노트북
├── backend/app/                # FastAPI 서버 (C-MAPSS/AI4I/Scania ONNX + MuJoCo API)
├── frontend/                   # React + TypeScript + Vite + Vanilla CSS 운영 콘솔
├── docs/                       # EDA·벤치마크 리포트, ADR-001~005, 지표 JSON
└── tests/
    ├── test_pdm_pipeline.py
    ├── test_pdm_models_and_onnx.py
    ├── test_mujoco_env_and_cbf.py
    ├── test_phase5_upgrades.py
    ├── test_phase7_real_datasets.py
    └── test_api_e2e.py
```

## 핵심 결과 요약

### 1. Phase 1: 데이터 누수 점검 ([`docs/EDA-phase1-report.md`](docs/EDA-phase1-report.md), [`docs/ADR-001-dataset-selection.md`](docs/ADR-001-dataset-selection.md))
- C-MAPSS `FD001`: 상수 센서 6개(`s1, s5, s10, s16, s18, s19`) 제거. 무작위 분할 시 `100/100` 엔진이 중복되므로 엔진 ID 기준으로 `Train 80대 / Val 20대 / 공식 Test 100대` 분리.
- AI4I 2020: 사후 플래그(`TWF, HDF, PWF, OSF`) 합집합만으로 `ROC-AUC 0.98673` 누수가 발생하므로 7개 금지 컬럼 제외 후 물리 피처(`temp_diff_k`, `mech_power_w`, `wear_torque_product`, `power_to_wear_ratio`) 추가.

### 2. Phase 2: 예지보전 모델 및 ONNX 서빙 ([`docs/BENCHMARK-phase2-pdm.md`](docs/BENCHMARK-phase2-pdm.md), [`docs/ADR-002-pdm-model-selection.md`](docs/ADR-002-pdm-model-selection.md))
- C-MAPSS `FD001` RUL (7종 비교): 전체 최저 검증 오차 `gbdt_blend_ensemble`(`VAL RMSE 9.4729`, `TEST RMSE 11.4026`), 단일 ONNX 모델 `catboost`(`VAL RMSE 9.7101 -> 9.5756`, `TEST RMSE 11.4209`, ONNX `p99 0.2253ms`). `pytorch_1d_cnn_rul`은 31채널 팽창 잔차 구조 확장으로 `TEST RMSE 15.6807 -> 13.3662`, `PHM08 427.83 -> 233.54`(-45.4%) 개선(ONNX `p99 0.1332ms`, `8.59x`).
- AI4I 2020 고장 분류 (8종 비교): Optuna 탐색을 추가한 `catboost`가 기존 `xgboost`를 교체(`VAL PR-AUC 0.82476 -> 0.87309`, `TEST PR-AUC 0.86263 -> 0.91410`, ONNX `p99 0.0396ms`, `8.08x`). 운영 기준별 테스트 결과(미탐 비용 100, 오탐 비용 5 가정): 검증셋 비용 최적값 `0.051901`(API `INSPECT` 기본값) 기준 `FN=2 / FP=120 / 비용/1k 400.0`, `0.20` 기준 `FN=8 / FP=18 / 비용/1k 445.0`, API `STOP 0.65` 기준 `FN=14 / FP=5 / 비용/1k 712.5`. `pytorch_mlp`도 `TEST PR-AUC 0.73211 -> 0.79177`로 상승.

### 3. Phase 3: MuJoCo 로봇팔 제어 및 HOCBF 안전 필터 ([`docs/BENCHMARK-phase3-physical-ai.md`](docs/BENCHMARK-phase3-physical-ai.md), [`docs/ADR-003-control-and-safety-selection.md`](docs/ADR-003-control-and-safety-selection.md))
- 고정 시드 30개 에피소드(정상 `health=1.0` 15회 + 열화 `health=0.45` 15회):
  - `pd_ik_raw`: 성공 `100.0%`, 위반률 `100.0%` (`414` 스텝)
  - `pd_ik_cbf`: 성공 `0.0%`, 위반률 `0.0%` (`0` 스텝, 국소 평형점 정지)
  - `ppo_raw` (`400k`): 성공 `100.0%`, 위반률 `43.3%` (`72` 스텝), 에너지 `31.940J`
  - `ppo_cbf` (`400k`): 성공 `0.0%`, 위반률 `0.0%` (`0` 스텝, 장애물 근접 정책이 CBF에 묶여 정지)
  - `sac_raw` (`120k`): 성공 `100.0%`, 위반률 `50.0%` (`49` 스텝), 에너지 `43.210J`
  - `sac_cbf` (선정, `120k`): 성공 `100.0%` (정상 `100.0%` / 열화 `100.0%`, 이전 `20.0%`), 위반률 `0.0%` (`0` 스텝, 최소 이격 `+0.0452m`), 에너지 `13.281J`, 제어 `p99 1.8163ms`

### 4. Phase 5~6: 다중 운용 조건 · 강건 HOCBF · 3-DOF 이동 장애물 ([`docs/BENCHMARK-phase5-upgrades.md`](docs/BENCHMARK-phase5-upgrades.md), [`docs/ADR-004-phase5-robust-3d-and-multicondition.md`](docs/ADR-004-phase5-robust-3d-and-multicondition.md))
- C-MAPSS `FD001~FD004`: K-Means(6) 군집 정규화와 팽창 잔차 TCN+어텐션 하이브리드(`gbdt_pytorch_hybrid`)로 `FD002` `TEST RMSE 15.2187 -> 10.7846`(`-4.4341`), `PHM08 1105.76 -> 529.36`(-52.1%) 개선. 통합 `ALL` 707개 엔진에서 `gbdt_blend_ensemble` `TEST RMSE 11.1538`, `R2 0.9298`. 대시보드 `PdmView`에 `FD001~FD004` 실제 테스트 엔진 12기를 연결해 실시간 다중 조건 추론 지원.
- Sim-to-Real ±20% 동역학 섭동(명목 모델 분리, 5개 조건 × 30시드 = 150 에피소드): `sac_dr_cbf_robust`(`d=0.5, +0.5cm`, 권장) 성공 `98.7%` / 위반 `0.0%` / 최소 이격 `+0.0438m` / 최대 `p99 2.3611ms`. `ppo_inloop_cbf`는 Actor+Critic BC 사전 학습(60에피소드)과 도메인 랜덤화로 `0.0% -> 42.7% -> 72.7% -> 83.3%`(위반 `0`건, 최소 이격 `+0.0432m`)까지 회복.
- 3-DOF 공간 로봇팔 + 이동 장애물(바닥 `z >= 0.08m`): ±20% 질량·마찰 섭동 120 에피소드에서 표준 `sac3d_cbf` 위반 `5.0%`(`159` 스텝)를 강건 여유 `(d=1.0, +1.6cm)`로 위반 `0.0%`(성공 `86.7%`)로 낮췄고, `sac3d_dr_cbf_robust`(40k DR 미세조정)로 위반 `0.0%`를 유지하며 성공 `100.0%` / 최소 이격 `+0.0467m` / 최대 `p99 2.6865ms`를 기록.

### 5. Phase 7: 5-Fold OOF 검증 및 실측 산업 데이터셋 2종 ([`docs/BENCHMARK-phase7-real-datasets.md`](docs/BENCHMARK-phase7-real-datasets.md), [`docs/ADR-005-phase7-real-datasets-and-kfold.md`](docs/ADR-005-phase7-real-datasets-and-kfold.md))
- C-MAPSS 5-Fold `GroupKFold(unit_id)`: `FD001` `11.0894`(PHM08 `176.25`), `FD002` `10.7443`(OOF `10.7578`, PHM08 `516.64`), `FD003` `10.1972`, `FD004` `11.6299`, 통합 `ALL` `11.0093`(PHM08 `1622.43`, ONNX `p99 0.2566ms`).
- UCI 421 Scania APS Failure (학습 `60,000` / 테스트 `16,000`, 결측 `8.33%`, 비용 `10*FP + 500*FN`): `calibrated_gbdt_pt_blend` `TEST PR-AUC 0.93440`, 비용 `9,930`; `xgboost` 비용 `9,600`(Bayes 임계 `9,400`, `FN=11`); 단일 ONNX `lightgbm` `diff=0.0`, `p99 0.0801ms`. 대시보드 `PdmView`에서 공식 테스트 트럭 12대 실시간 진단 및 TreeSHAP 상위 5개 센서 지원.
- UCI 791 MetroPT-3 (원시 `1,516,948`행 -> 5분 창 `50,782`행, 공기 누출 `F1~F4`): 여름철 `Oil_temperature` PSI `4.5416` 계절성 드리프트 확인. 정상 학습 비지도 `IsolationForest`는 `F1~F4` `4/4` 탐지(`ROC-AUC 0.97553`, `PR-AUC 0.37155`, 오탐 구간 `1.387`개/일)한 반면, `F1~F2`만 본 지도학습 모델은 `F4` 양상(`DV_pressure=-0.01`) 차이로 `0/1` 탐지에 그침.

## 실행 방법

```bash
# 1) 가상환경 및 의존성 설치
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[ml,physics,dev]"

# 2) Phase 1: 공개 데이터 다운로드·EDA·전처리 파이프라인
.venv/bin/python -m ml.data.download
.venv/bin/python -m ml.data.eda
.venv/bin/python -m ml.features.pipeline

# 3) Phase 2: 예지보전 모델 벤치마크·ONNX 변환·SHAP/PSI 분석
.venv/bin/python -m ml.training.benchmark
.venv/bin/python -m ml.serving.export_onnx
.venv/bin/python -m ml.serving.explain

# 4) Phase 3: MuJoCo PPO(400k)/SAC(120k) 학습 및 제어기 6종 평가
.venv/bin/python -m physics.benchmark_controllers

# 5) Phase 5~7: 다중 조건 5-Fold·실측 산업 데이터·강건성·3D 기본/DR 벤치마크
.venv/bin/python -m ml.features.multi_cmapss
# 개별 4개 서브셋(FD001~FD004)+통합 전체 실행은 소문자 --stage all (통합만 실행 시 --stage ALL)
.venv/bin/python -m ml.training.benchmark_cmapss_kfold --stage all
.venv/bin/python -m ml.data.download_real_industrial
.venv/bin/python -m ml.training.benchmark_scania_aps --folds 0,1,2 --no-finalize
.venv/bin/python -m ml.training.benchmark_scania_aps --folds 3,4
.venv/bin/python -m ml.training.benchmark_metropt3
.venv/bin/python -m physics.benchmark_robust_and_inloop
# 3D DR 미세조정 전에 기본 정책(models/sac_arm3d.zip)을 먼저 학습합니다.
.venv/bin/python -m physics.benchmark_3d
.venv/bin/python -m physics.train_3d_dr_and_eval

# 6) Phase 4: 프론트엔드 빌드 및 FastAPI 통합 서버 실행
npm --prefix frontend install
npm --prefix frontend run build
PYTHONPATH=backend:. .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8010

# 7) 테스트 실행
PYTHONPATH=backend:. .venv/bin/pytest -v
```

CI (`.github/workflows/ci.yml`)는 `main` 푸시·PR마다 Python 3.12 `pytest`와 Node 22 프론트엔드 빌드를 실행합니다. 로컬 GPU나 Colab에서 `FD001~FD004` 결합 학습을 돌릴 때는 [`notebooks/train_physical_ai_gpu.ipynb`](notebooks/train_physical_ai_gpu.ipynb)를 사용하세요.
