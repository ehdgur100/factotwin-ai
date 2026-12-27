import type {
  BenchmarkBundle,
  ControllerName,
  FailurePredictResult,
  RulPredictResult,
  SampleEngineItem,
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
  simulateTwin: (payload: {
    controller: ControllerName
    seed: number
    health_index: number
    obstacle_enabled: boolean
  }) =>
    reqJson<TwinSimulateResult>('/api/twin/simulate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getBenchmarks: () => reqJson<BenchmarkBundle>('/api/analytics/benchmarks'),
}

export const CONTROLLER_OPTIONS: Array<{ value: ControllerName; label: string }> = [
  { value: 'sac_cbf', label: 'SAC + HOCBF 안전 필터 (선정)' },
  { value: 'sac_raw', label: 'SAC (안전 필터 없음)' },
  { value: 'ppo_cbf', label: 'PPO + HOCBF 안전 필터' },
  { value: 'ppo_raw', label: 'PPO (안전 필터 없음)' },
  { value: 'pd_ik_cbf', label: '작업공간 PD + HOCBF 안전 필터' },
  { value: 'pd_ik_raw', label: '작업공간 PD (안전 필터 없음)' },
]
