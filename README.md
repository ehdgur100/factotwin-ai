# FactoTwin AI

제조 예지보전(NASA C-MAPSS, UCI AI4I 2020)과 MuJoCo 3D 물리 시뮬레이션 기반 로봇팔 제어 및 HOCBF 안전 필터를 하나로 연결한 프로젝트입니다. 외부 유료 API 없이 Python 3.12 환경에서 데이터 누수 점검, 모델 비교(MLflow·Optuna), ONNX Runtime 서빙, 강화학습 제어, 실시간 웹 대시보드까지 로컬에서 재현할 수 있습니다.

## 구조

```mermaid
flowchart LR
    CMAPSS["NASA C-MAPSS FD001<br/>센서 시계열"] --> PdMRUL["CatBoost RUL ONNX<br/>0.0952ms (p99)"]
    AI4I["UCI AI4I 2020<br/>공정 센서"] --> PdMFail["XGBoost 고장 분류 ONNX<br/>0.0516ms (p99)"]
    PdMRUL --> Health["health_index = clip(RUL/125, 0.2, 1.0)"]
    Health --> Env["MuJoCo FactoryArmEnv<br/>토크 상한·마찰 댐핑 연동"]
    Env --> RL["PPO 우회 제어 정책<br/>(80k timesteps)"]
    RL --> CBF["2차 HOCBF-QP 안전 필터<br/>장애물·관절 한계 보정"]
    CBF --> Act["로봇팔 인가 토크 (100Hz)<br/>위반 0건 / p99 1.568ms"]
```

```text
factotwin-ai/
├── pyproject.toml
├── ml/
│   ├── data/                   # C-MAPSS(FD001~004)·AI4I 2020 다운로드 및 EDA/누수 점검
│   ├── features/               # 엔진 ID 분리, 인과적 롤링 통계, 물리 피처 생성
│   ├── evaluation/             # PHM08 비대칭 점수, PR-AUC, 비용 지표, PSI 드리프트
│   ├── training/               # 6·7종 모델 벤치마크(MLflow·Optuna), PyTorch 1D-CNN/MLP
│   └── serving/                # ONNX 변환/속도 측정, SHAP 기여도 및 PSI 분석
├── physics/
│   ├── mjcf/factory_arm.xml    # 2자유도 관절 로봇팔 MuJoCo 모델
│   ├── env.py                  # Gymnasium 환경 (health_index 열화 연동)
│   ├── safety_filter.py        # 2차 HOCBF-QP 토크 안전 필터, 작업공간 PD 제어기
│   └── benchmark_controllers.py# PD·PPO·SAC × Raw/HOCBF 6종 학습 및 평가
├── notebooks/
│   └── train_physical_ai_gpu.ipynb # RTX 4060 Ti / Colab GPU 확장 학습 노트북
├── backend/app/                # FastAPI 서버 (ONNX 추론 + MuJoCo 실시간 시뮬레이션 API)
├── frontend/                   # React + TypeScript + Vite + Vanilla CSS 운영 콘솔
├── docs/                       # EDA·벤치마크 리포트, ADR-001~003, 지표 JSON
└── tests/
    ├── test_pdm_pipeline.py
    ├── test_pdm_models_and_onnx.py
    ├── test_mujoco_env_and_cbf.py
    └── test_api_e2e.py
```

## 핵심 결과 요약

### 1. Phase 1: 데이터 누수 점검 ([`docs/EDA-phase1-report.md`](docs/EDA-phase1-report.md), [`docs/ADR-001-dataset-selection.md`](docs/ADR-001-dataset-selection.md))
- C-MAPSS `FD001`: 상수 센서 6개(`s1, s5, s10, s16, s18, s19`) 제거. 무작위 분할 시 `100/100` 엔진이 중복되므로 엔진 ID 기준으로 `Train 80대 / Val 20대 / 공식 Test 100대` 분리.
- AI4I 2020: 사후 플래그(`TWF, HDF, PWF, OSF`) 합집합만으로 `ROC-AUC 0.98673` 누수가 발생하므로 7개 금지 컬럼 제외 후 물리 피처(`temp_diff_k`, `mech_power_w`, `wear_torque_product`, `power_to_wear_ratio`) 추가.

### 2. Phase 2: 예지보전 모델 및 ONNX 서빙 ([`docs/BENCHMARK-phase2-pdm.md`](docs/BENCHMARK-phase2-pdm.md), [`docs/ADR-002-pdm-model-selection.md`](docs/ADR-002-pdm-model-selection.md))
- C-MAPSS `FD001` RUL (6종 비교): `catboost` 선정 (`VAL RMSE 9.7101`, `TEST RMSE 11.1868`, `PHM08 173.53`). ONNX `batch=1` `p99 0.6008 -> 0.0952ms` (`6.31x`).
- AI4I 2020 고장 분류 (7종 비교): `xgboost` 선정 (`VAL PR-AUC 0.85033`, `TEST PR-AUC 0.86710`, `비용/1k 490.0`). 비지도 `isolation_forest`(`0.10876`) 대비 큰 차이. ONNX `p99 0.1571 -> 0.0516ms` (`3.04x`).

### 3. Phase 3: MuJoCo 로봇팔 제어 및 HOCBF 안전 필터 ([`docs/BENCHMARK-phase3-physical-ai.md`](docs/BENCHMARK-phase3-physical-ai.md), [`docs/ADR-003-control-and-safety-selection.md`](docs/ADR-003-control-and-safety-selection.md))
- 고정 시드 30개 에피소드(정상 `health=1.0` 15회 + 열화 `health=0.45` 15회):
  - `pd_ik_raw`: 성공 `100.0%`, 위반률 `100.0%` (`414` 스텝)
  - `pd_ik_cbf`: 성공 `0.0%`, 위반률 `0.0%` (`0` 스텝, 국소 평형점 정지)
  - `ppo_raw`: 성공 `66.7%`, 위반률 `60.0%` (`38` 스텝), 에너지 `70.395J`
  - `ppo_cbf` (선정): 성공 `73.3%` (열화 `80.0%`), 위반률 `0.0%` (`0` 스텝), 에너지 `13.267J`, 제어 `p99 1.5675ms`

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

# 4) Phase 3: MuJoCo PPO/SAC 학습 및 제어기 6종 평가
.venv/bin/python -m physics.benchmark_controllers

# 5) Phase 4: 프론트엔드 빌드 및 FastAPI 통합 서버 실행
npm --prefix frontend install
npm --prefix frontend run build
PYTHONPATH=backend:. .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8010

# 6) 테스트 실행
PYTHONPATH=backend:. .venv/bin/pytest -v
```

CI (`.github/workflows/ci.yml`)는 `main` 푸시·PR마다 Python 3.12 `pytest`와 Node 22 프론트엔드 빌드를 실행합니다. 로컬 GPU나 Colab에서 `FD001~FD004` 장기 학습과 SAC 20만 스텝 학습을 돌릴 때는 [`notebooks/train_physical_ai_gpu.ipynb`](notebooks/train_physical_ai_gpu.ipynb)를 사용하세요.
