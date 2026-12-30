import type {
  BenchmarkBundle,
  Controller3DName,
  ControllerName,
  FailurePredictResult,
  RulPredictResult,
  SampleEngineItem,
  ScaniaPredictResult,
  ScaniaSampleItem,
  Twin3DSimulateResult,
  TwinSimulateResult,
} from './types'

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  })
  if (!res.ok) {
    let detail = `요청 실패 (${res.status})`
    try {
      const body = await res.json()
      if (body?.detail) detail = String(body.detail)
    } catch {
      // ignore parse errors
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  getSampleEngines: () => reqJson<SampleEngineItem[]>('/api/pdm/sample-engines'),
  predictRul: (engine_id: string, degradation_shift = 0) =>
    reqJson<RulPredictResult>('/api/pdm/predict-rul', {
      method: 'POST',
      body: JSON.stringify({ engine_id, degradation_shift }),
    }),
  predictFailure: (payload: {
    air_temp_k: number
    process_temp_k: number
    rotational_speed_rpm: number
    torque_nm: number
    tool_wear_min: number
    product_type: 'L' | 'M' | 'H'
  }) =>
    reqJson<FailurePredictResult>('/api/pdm/predict-failure', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getScaniaSamples: () => reqJson<ScaniaSampleItem[]>('/api/pdm/scania-samples'),
  predictScania: (truck_id: string) =>
    reqJson<ScaniaPredictResult>('/api/pdm/predict-scania', {
      method: 'POST',
      body: JSON.stringify({ truck_id }),
    }),
  simulateTwin: (payload: {
    controller: ControllerName
    seed: number
    health_index: number
    obstacle_enabled: boolean
    mass_scale?: number
    damping_scale?: number
    robust_cbf?: boolean
  }) =>
    reqJson<TwinSimulateResult>('/api/twin/simulate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  simulateTwin3D: (payload: {
    controller: Controller3DName
    seed: number
    health_index: number
    obstacle_enabled: boolean
    moving_obstacle: boolean
    mass_scale?: number
    damping_scale?: number
    robust_cbf?: boolean
  }) =>
    reqJson<Twin3DSimulateResult>('/api/twin/simulate-3d', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getBenchmarks: () => reqJson<BenchmarkBundle>('/api/analytics/benchmarks'),
}

export const CONTROLLER_OPTIONS: Array<{ value: ControllerName; label: string }> = [
  { value: 'sac_cbf', label: 'SAC + HOCBF 안전 필터 (선정)' },
  { value: 'sac_dr_cbf', label: '도메인 랜덤화 SAC + HOCBF (강건 권장)' },
  { value: 'ppo_inloop_cbf', label: 'CBF 내장 학습 PPO + HOCBF' },
  { value: 'sac_dr_raw', label: '도메인 랜덤화 SAC (필터 없음)' },
  { value: 'sac_raw', label: 'SAC (안전 필터 없음)' },
  { value: 'ppo_cbf', label: 'PPO + HOCBF 안전 필터' },
  { value: 'ppo_raw', label: 'PPO (안전 필터 없음)' },
  { value: 'pd_ik_cbf', label: '작업공간 PD + HOCBF 안전 필터' },
  { value: 'pd_ik_raw', label: '작업공간 PD (안전 필터 없음)' },
]

export const CONTROLLER_3D_OPTIONS: Array<{ value: Controller3DName; label: string }> = [
  { value: 'sac3d_dr_cbf', label: '도메인 랜덤화 3D SAC + 시간가변 HOCBF (강건 권장)' },
  { value: 'sac3d_cbf', label: '3D SAC + 시간가변 HOCBF (선정)' },
  { value: 'ppo3d_cbf', label: '3D PPO + 시간가변 HOCBF' },
  { value: 'sac3d_dr_raw', label: '도메인 랜덤화 3D SAC (필터 없음)' },
  { value: 'sac3d_raw', label: '3D SAC (안전 필터 없음)' },
  { value: 'ppo3d_raw', label: '3D PPO (안전 필터 없음)' },
  { value: 'pd3d_cbf', label: '3D PD + 시간가변 HOCBF' },
  { value: 'pd3d_raw', label: '3D PD (안전 필터 없음)' },
]
