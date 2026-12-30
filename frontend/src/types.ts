export type ViewTab = 'twin' | 'pdm' | 'pdm-bench' | 'control-bench'

export type ControllerName =
  | 'pd_ik_raw'
  | 'pd_ik_cbf'
  | 'ppo_raw'
  | 'ppo_cbf'
  | 'ppo_inloop_cbf'
  | 'sac_raw'
  | 'sac_cbf'
  | 'sac_dr_raw'
  | 'sac_dr_cbf'

export type Controller3DName =
  | 'pd3d_raw'
  | 'pd3d_cbf'
  | 'ppo3d_raw'
  | 'ppo3d_cbf'
  | 'sac3d_raw'
  | 'sac3d_cbf'
  | 'sac3d_dr_raw'
  | 'sac3d_dr_cbf'

export interface ScaniaSampleItem {
  truck_id: string
  group_tag: string
  true_label: number
  missing_ratio: number
  cached_prob: number
}

export interface ScaniaPredictResult {
  truck_id: string
  group_tag: string
  true_label: number
  missing_ratio: number
  model_name: string
  calibrator_method: string
  raw_probability: number
  failure_probability: number
  threshold_cost: number
  decision: string
  risk_level: string
  top_sensors: Array<{ feature: string; contribution: number }>
  runtime: string
  inference_latency_ms: number
}

export interface SampleEngineItem {
  engine_id: string
  unit_id: number
  subset?: string
  regimes?: number
  regime_id?: number
  observed_cycle: number
  true_rul: number
  cached_pred_rul: number
  health_index: number
  risk_level: string
}

export interface RulPredictResult {
  engine_id: string
  subset?: string
  regimes?: number
  regime_id?: number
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
  threshold_inspect?: number
  threshold_stop?: number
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
  requested_controller?: ControllerName
  executed_controller?: ControllerName
  fallback_used?: boolean
  fallback_to_pd: boolean
  fallback_reason?: string | null
  seed: number
  health_index: number
  mass_scale?: number
  damping_scale?: number
  robust_cbf?: boolean
  tau_max: [number, number]
  obstacle_enabled: boolean
  link_lengths: [number, number]
  obs_radius: number
  safe_radius: number
  target_pos: [number, number]
  obstacle_pos: [number, number]
  summary: {
    success: boolean
    settled_success?: boolean
    settled_steps?: number
    final_dist_m: number
    ever_violated: boolean
    violation_steps: number
    obs_violation_steps?: number
    floor_violation_steps?: number
    joint_pos_violation_steps?: number
    joint_vel_violation_steps?: number
    min_clearance_m: number
    energy_j: number
    steps: number
    cbf_intervention_rate: number
    control_latency_p50_ms: number
    control_latency_p99_ms: number
  }
  frames: TwinFrame[]
}

export interface Twin3DFrame {
  step: number
  q: [number, number, number]
  shoulder: [number, number, number]
  elbow: [number, number, number]
  ee: [number, number, number]
  obstacle_pos: [number, number, number]
  clearance_m: number
  tau: [number, number, number]
  violated: boolean
  cbf_intervened: boolean
}

export interface Twin3DSimulateResult {
  controller: Controller3DName
  requested_controller?: Controller3DName
  executed_controller?: Controller3DName
  fallback_used?: boolean
  fallback_to_pd: boolean
  fallback_reason?: string | null
  seed: number
  health_index: number
  mass_scale: number
  damping_scale?: number
  robust_cbf: boolean
  obstacle_enabled: boolean
  moving_obstacle: boolean
  tau_max: [number, number, number]
  link_lengths: [number, number]
  obs_radius: number
  safe_radius: number
  floor_z_min: number
  target_pos: [number, number, number]
  summary: {
    success: boolean
    settled_success?: boolean
    settled_steps?: number
    final_dist_m: number
    ever_violated: boolean
    violation_steps: number
    obs_violation_steps?: number
    floor_violation_steps?: number
    joint_pos_violation_steps?: number
    joint_vel_violation_steps?: number
    min_clearance_m: number
    energy_j: number
    steps: number
    cbf_intervention_rate: number
    control_latency_p50_ms: number
    control_latency_p99_ms: number
  }
  frames: Twin3DFrame[]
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

export interface CmapssMultiReport {
  active_sensor_count: number
  feature_count_unified: number
  fd002_regime_norm_ablation: {
    raw_best_model: string
    raw_test_rmse: number
    raw_phm08: number
    norm_best_model: string
    norm_test_rmse: number
    norm_phm08: number
    test_rmse_gain: number
  }
  subsets: Record<
    string,
    {
      regimes: number
      train_rows: number
      val_rows: number
      test_engines: number
      best_model: string
      models: Array<{
        model: string
        val_rmse: number
        test_rmse: number
        test_mae: number
        test_r2: number
        test_nasa_score: number
      }>
    }
  >
  unified_all: {
    train_rows: number
    val_rows: number
    test_engines: number
    best_overall_model: string
    best_gbdt_model: string
    models: Array<{
      model: string
      val_rmse: number
      test_rmse: number
      test_mae: number
      test_r2: number
      test_nasa_score: number
    }>
    per_subset_breakdown: Record<
      string,
      { test_engines: number; test_rmse: number; test_mae: number; test_r2: number; test_nasa_score: number }
    >
    onnx_serving: {
      model_name: string
      onnx_size_kb: number
      max_abs_diff_vs_native: number
      single_p99_ms: number
    }
  }
  total_time_sec: number
}

export interface RobustnessReport {
  inloop_ppo_timesteps: number
  inloop_ppo_train_sec: number
  robust_cbf_params: { robust_disturbance_bound: number; extra_margin_m: number }
  regimes: Array<{ name: string; label: string }>
  controllers: Record<
    string,
    {
      controller: string
      label: string
      aggregate: {
        episodes: number
        success_rate: number
        safety_violation_rate: number
        total_violation_steps: number
        min_clearance_m: number
        mean_energy_j: number
        control_latency_p99_ms: number
      }
      per_regime: Array<{
        regime: string
        label: string
        success_rate: number
        safety_violation_rate: number
        total_violation_steps: number
        min_clearance_m: number
        control_latency_p99_ms: number
      }>
    }
  >
  total_time_sec: number
}

export interface Benchmark3DReport {
  environment: {
    engine: string
    links_m: number[]
    obstacle_radius_m: number
    safe_radius_m: number
    floor_z_min_m: number
    moving_obstacle: boolean
    eval_episodes: number
  }
  training: {
    ppo3d_timesteps: number
    sac3d_timesteps: number
    ppo3d_train_sec: number
    sac3d_train_sec: number
  }
  selected_controller: string
  controllers: ControllerBenchmarkRow[]
  robustness_3d?: {
    robust_cbf_params: { robust_disturbance_bound: number; extra_margin_m: number }
    regimes: Array<{ name: string; label: string }>
    controllers: Record<
      string,
      {
        controller: string
        label: string
        aggregate: {
          episodes: number
          success_rate: number
          safety_violation_rate: number
          total_violation_steps: number
          min_clearance_m: number
          mean_energy_j: number
          control_latency_p99_ms: number
        }
      }
    >
    eval_time_sec: number
  }
  total_time_sec: number
}

export interface Phase7CmapssKfoldReport {
  subsets: Record<
    string,
    {
      regimes?: number
      train_rows: number
      train_engines: number
      test_engines: number
      best_model: string
      models: Array<{
        model: string
        oof_rmse: number
        test_rmse: number
        test_mae: number
        test_r2: number
        test_nasa_score: number
        oof_test_gap?: number
      }>
      blend_weights?: Record<string, number>
    }
  >
  unified_all?: {
    train_rows: number
    test_engines: number
    best_overall_model: string
    blend_weights?: Record<string, number>
    models: Array<{
      model: string
      oof_rmse: number
      test_rmse: number
      test_mae: number
      test_r2: number
      test_nasa_score: number
      oof_test_gap?: number
    }>
    per_subset_breakdown?: Record<
      string,
      { test_engines: number; test_rmse: number; test_mae: number; test_r2: number; test_nasa_score: number }
    >
    onnx_serving?: {
      model_name: string
      onnx_size_kb: number
      max_abs_diff_vs_native: number
      single_p99_ms: number
    }
  }
  total_time_sec?: number
}

export interface Phase7ScaniaApsReport {
  dataset: {
    source: string
    train_rows: number
    train_pos: number
    train_pos_pct: number
    test_rows: number
    test_pos: number
    test_pos_pct: number
    sensor_count_raw: number
    feature_count_used: number
    missing_summary: {
      train_overall_missing_pct: number
      test_overall_missing_pct: number
      cols_over_50pct_missing: number
    }
  }
  cost_matrix: { fp_cost: number; fn_cost: number; bayes_threshold: number }
  best_overall_model: string
  best_gbdt_model: string
  models: Array<{
    model: string
    oof_pr_auc: number
    calibrator_method: string
    threshold_cost: number
    raw_test: { pr_auc: number; brier: number; ece: number; scania_cost: number; bayes_thr_cost: number }
    calibrated_test: {
      pr_auc: number
      roc_auc: number
      recall_at_fpr_1pct: number
      f1: number
      brier: number
      ece: number
      scania_cost: number
      bayes_thr_cost: number
      confusion_matrix: { tn: number; fp: number; fn: number; tp: number }
    }
    train_time_sec: number
  }>
  global_top_10_shap: Array<{ feature: string; mean_abs_shap: number }>
  onnx_serving: {
    model_name: string
    onnx_file: string
    onnx_size_kb: number
    max_abs_diff_vs_native: number
    parity_passed: boolean
    single_p50_ms: number
    single_p99_ms: number
  }
  total_time_sec: number
}

export interface Phase7MetroPt3Report {
  dataset: {
    source: string
    raw_rows: number
    window_rows_5min: number
    feature_count_no_oil_level: number
    feature_count_with_oil_level: number
    failures: Array<{ id: string; start: string; end: string }>
  }
  seasonal_drift_psi: Array<{ sensor: string; psi_feb_vs_summer: number }>
  task1_unsupervised_normal_only: {
    split: string
    models: Array<{
      model: string
      events_total: number
      events_caught: number
      mean_lead_min_on_caught: number | null
      false_alarm_segments_per_day: number
      pr_auc_nopa: number
      roc_auc_nopa: number
    }>
  }
  task2_supervised_early_warning: {
    split: string
    selected_gbdt_model: string
    without_oil_temp_level: Array<{
      model: string
      val_pr_auc: number
      test_f4: {
        events_total: number
        events_caught: number
        mean_lead_min_on_caught: number | null
        false_alarm_segments_per_day: number
        pr_auc_nopa: number
        roc_auc_nopa: number
      }
      train_time_sec: number
    }>
    with_oil_temp_level_ablation: Array<{
      model: string
      val_pr_auc: number
      test_f4: {
        events_total: number
        events_caught: number
        false_alarm_segments_per_day: number
        pr_auc_nopa: number
      }
    }>
  }
  onnx_serving: {
    model_name: string
    onnx_file: string
    onnx_size_kb: number
    max_abs_diff_vs_native: number
    parity_passed: boolean
    single_p50_ms: number
    single_p99_ms: number
  }
  total_time_sec: number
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
  phase5_cmapss_multi?: CmapssMultiReport | null
  phase5_robustness?: RobustnessReport | null
  phase5_3d_moving?: Benchmark3DReport | null
  phase7_cmapss_kfold?: Phase7CmapssKfoldReport | null
  phase7_scania_aps?: Phase7ScaniaApsReport | null
  phase7_metropt3?: Phase7MetroPt3Report | null
  runtime: {
    pdm: {
      cmapss_onnx_loaded: boolean
      cmapss_multi_onnx_loaded?: boolean
      ai4i_onnx_loaded: boolean
      scania_onnx_loaded?: boolean
      sample_engine_count: number
      sample_scania_count?: number
    }
    twin: {
      mujoco_ready: boolean
      ppo_loaded: boolean
      ppo_inloop_loaded?: boolean
      sac_loaded: boolean
      sac_dr_loaded?: boolean
      ppo3d_loaded?: boolean
      sac3d_loaded?: boolean
      sac3d_dr_loaded?: boolean
    }
  }
}
