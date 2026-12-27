export type ViewTab = 'twin' | 'pdm' | 'pdm-bench' | 'control-bench'

export type ControllerName =
  | 'pd_ik_raw'
  | 'pd_ik_cbf'
  | 'ppo_raw'
  | 'ppo_cbf'
  | 'sac_raw'
  | 'sac_cbf'

export interface SampleEngineItem {
  engine_id: string
  unit_id: number
  observed_cycle: number
  true_rul: number
  cached_pred_rul: number
  health_index: number
  risk_level: string
}

export interface RulPredictResult {
  engine_id: string
  observed_cycle: number
  true_rul: number
  predicted_rul: number
  health_index: number
  risk_level: string
  recommended_action: string
  runtime: string
  inference_latency_ms: number
}

export interface FailurePredictResult {
  failure_probability: number
  decision: string
  risk_level: string
  physics_features: {
    temp_diff_k: number
    mech_power_w: number
    wear_torque_product: number
    power_to_wear_ratio: number
  }
  runtime: string
  inference_latency_ms: number
}

export interface TwinFrame {
  step: number
  q: [number, number]
  elbow: [number, number]
  ee: [number, number]
  clearance_m: number
  tau: [number, number]
  violated: boolean
  cbf_intervened: boolean
}

export interface TwinSimulateResult {
  controller: ControllerName
  fallback_to_pd: boolean
  seed: number
  health_index: number
  tau_max: [number, number]
  obstacle_enabled: boolean
  link_lengths: [number, number]
  obs_radius: number
  safe_radius: number
  target_pos: [number, number]
  obstacle_pos: [number, number]
  summary: {
    success: boolean
    final_dist_m: number
    ever_violated: boolean
    violation_steps: number
    min_clearance_m: number
    energy_j: number
    steps: number
    cbf_intervention_rate: number
    control_latency_p50_ms: number
    control_latency_p99_ms: number
  }
  frames: TwinFrame[]
}

export interface CmapssModelRow {
  model: string
  family: string
  val_rmse: number
  rmse: number
  mae: number
  r2: number
  nasa_score: number
  early_pred_count: number
  late_pred_count: number
  train_time_sec: number
  latency_ms: { p99_ms: number }
}

export interface Ai4iModelRow {
  model: string
  family: string
  val_pr_auc: number
  pr_auc: number
  roc_auc: number
  recall_at_fpr_1pct: number
  f1_at_val_threshold: number
  expected_cost_per_1k: number
  train_time_sec: number
  latency_ms: { p99_ms: number }
}

export interface ServingRow {
  track: string
  model_name: string
  onnx_size_kb: number
  max_abs_diff_vs_native: number
  single_row_native: { p99_ms: number }
  single_row_onnx: { p99_ms: number }
  single_p99_speedup: number
}

export interface ExplainTrack {
  model_name: string
  shap_sample_rows: number
  global_top_10_shap: Array<{ feature: string; mean_abs_shap: number }>
  drift_audit: {
    feature_count: number
    alert_feature_count: number
    warning_feature_count: number
    prediction_score_psi: { psi: number; status: string }
    top_drifted_features: Array<{ feature: string; psi: number; status: string }>
  }
}

export interface ControllerBenchmarkRow {
  controller: string
  label: string
  use_cbf: boolean
  episodes: number
  success_rate: number
  normal_success_rate: number
  degraded_success_rate: number
  mean_final_dist_m: number
  safety_violation_rate: number
  total_violation_steps: number
  min_clearance_m: number
  mean_energy_j: number
  cbf_intervention_rate: number
  control_latency_p50_ms: number
  control_latency_p99_ms: number
}

export interface BenchmarkBundle {
  phase2_pdm: {
    total_time_sec: number
    tracks: {
      cmapss_fd001_rul: {
        best_model: string
        test_last_engines: number
        feature_count: number
        models: CmapssModelRow[]
      }
      ai4i2020_failure: {
        best_model: string
        test_rows: number
        test_failure_count: number
        feature_count: number
        models: Ai4iModelRow[]
      }
    }
  } | null
  phase2_serving: Record<string, ServingRow> | null
  phase2_explain_drift: Record<string, ExplainTrack> | null
  phase3_physical_ai: {
    environment: {
      engine: string
      links_m: number[]
      obstacle_radius_m: number
      safety_margin_m: number
      safe_radius_m: number
      eval_episodes: number
      normal_health: number
      degraded_health: number
    }
    training: {
      ppo_timesteps: number
      sac_timesteps: number
      ppo_train_sec: number
      sac_train_sec: number
    }
    selection_rule: string
    selected_controller: string
    controllers: ControllerBenchmarkRow[]
    total_time_sec: number
  } | null
  runtime: {
    pdm: { cmapss_onnx_loaded: boolean; ai4i_onnx_loaded: boolean; sample_engine_count: number }
    twin: { mujoco_ready: boolean; ppo_loaded: boolean; sac_loaded: boolean }
  }
}
