"""FactoTwin AI 백엔드 경로 및 기본 상수 설정."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = BASE_DIR / "models"
ARTIFACTS_DIR = BASE_DIR / "docs" / "artifacts"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
SAMPLE_ENGINES_PATH = Path(__file__).resolve().parent / "data" / "sample_engines.json"
SAMPLE_ENGINES_MULTI_PATH = Path(__file__).resolve().parent / "data" / "sample_engines_multi.json"
SAMPLE_SCANIA_PATH = Path(__file__).resolve().parent / "data" / "sample_scania_trucks.json"

RUL_CLIP = 125.0
CMAPSS_ONNX_NAME = "cmapss_fd001_rul__catboost.onnx"
CMAPSS_MULTI_ONNX_NAME = "cmapss_all__catboost.onnx"
AI4I_ONNX_NAME = "ai4i2020_failure__catboost.onnx"
SCANIA_ONNX_NAME = "scania_aps__lightgbm.onnx"
PPO_MODEL_NAME = "ppo_factory_arm.zip"
SAC_MODEL_NAME = "sac_factory_arm.zip"
SAC_DR_MODEL_NAME = "sac_dr_factory_arm.zip"
PPO_INLOOP_MODEL_NAME = "ppo_inloop_factory_arm.zip"
PPO_3D_MODEL_NAME = "ppo_arm3d.zip"
SAC_3D_MODEL_NAME = "sac_arm3d.zip"
SAC_3D_DR_MODEL_NAME = "sac_arm3d_dr.zip"
