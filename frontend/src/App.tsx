import { useCallback, useEffect, useState } from 'react'
import { Activity, BarChart3, Cpu, ShieldCheck, Wrench } from 'lucide-react'
import { api } from './api'
import { ControlBenchView } from './components/ControlBenchView'
import { PdmBenchView } from './components/PdmBenchView'
import { PdmView } from './components/PdmView'
import { TwinView } from './components/TwinView'
import type {
  BenchmarkBundle,
  ControllerName,
  SampleEngineItem,
  TwinSimulateResult,
  ViewTab,
} from './types'

const VIEW_META: Record<ViewTab, { title: string; desc: string }> = {
  twin: {
    title: '디지털 트윈 · 로봇 제어실',
    desc: 'MuJoCo 2자유도 로봇팔에 PD·PPO·SAC 제어기와 실시간 HOCBF 안전 필터를 적용해 궤적과 이격거리를 확인합니다.',
  },
  pdm: {
    title: '예지보전 실시간 진단',
    desc: 'NASA C-MAPSS RUL과 AI4I 2020 고장 확률을 ONNX Runtime으로 추론하고 health_index를 로봇 시뮬레이션에 연동합니다.',
  },
  'pdm-bench': {
    title: '예지보전 벤치마크',
    desc: 'C-MAPSS 7종 회귀 모델, AI4I 8종 분류 모델, ONNX 지연시간, SHAP 기여도 및 PSI 드리프트 점검 결과입니다.',
  },
  'control-bench': {
    title: '피지컬 AI 제어 벤치마크',
    desc: '정상 및 열화(health=0.45) 설비 조건에서 제어기 6종의 도달 성공률, 안전 위반률, 제어 지연을 비교합니다.',
  },
}

export function App() {
  const [tab, setTab] = useState<ViewTab>('twin')
  const [controller, setController] = useState<ControllerName>('sac_cbf')
  const [seed, setSeed] = useState(1003)
  const [healthIndex, setHealthIndex] = useState(1.0)
  const [obstacleEnabled, setObstacleEnabled] = useState(true)

  const [simResult, setSimResult] = useState<TwinSimulateResult | null>(null)
  const [simLoading, setSimLoading] = useState(false)
  const [engines, setEngines] = useState<SampleEngineItem[]>([])
  const [benchmarks, setBenchmarks] = useState<BenchmarkBundle | null>(null)
  const [errorBanner, setErrorBanner] = useState<string | null>(null)

  const runSimulation = useCallback(
    async (overrides?: Partial<{ controller: ControllerName; healthIndex: number }>) => {
      setSimLoading(true)
      setErrorBanner(null)
      try {
        const res = await api.simulateTwin({
          controller: overrides?.controller ?? controller,
          seed,
          health_index: overrides?.healthIndex ?? healthIndex,
          obstacle_enabled: obstacleEnabled,
        })
        setSimResult(res)
      } catch (e) {
        setErrorBanner(e instanceof Error ? e.message : 'MuJoCo 시뮬레이션 호출 오류')
      } finally {
        setSimLoading(false)
      }
    },
    [controller, seed, healthIndex, obstacleEnabled],
  )

  useEffect(() => {
    void api.getSampleEngines().then(setEngines).catch(() => {})
    void api.getBenchmarks().then(setBenchmarks).catch(() => {})
    void api
      .simulateTwin({
        controller: 'sac_cbf',
        seed: 1003,
        health_index: 1.0,
        obstacle_enabled: true,
      })
      .then(setSimResult)
      .catch((e) => setErrorBanner(e instanceof Error ? e.message : '초기 시뮬레이션 오류'))
  }, [])

  const handleApplyHealthToTwin = (h: number) => {
    setHealthIndex(h)
    setTab('twin')
    void runSimulation({ healthIndex: h })
  }

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="주 탐색 메뉴">
        <div className="brand">
          <div className="brand-mark">
            <span className="brand-icon" aria-hidden="true">
              <Cpu size={16} />
            </span>
            FactoTwin AI
          </div>
          <p className="brand-sub">제조 예지보전 · 피지컬 AI 제어</p>
        </div>

        <nav className="nav-list">
          <button
            id="nav-twin"
            type="button"
            className={`nav-btn ${tab === 'twin' ? 'active' : ''}`}
            onClick={() => setTab('twin')}
          >
            <Activity size={16} />
            디지털 트윈 제어실
          </button>
          <button
            id="nav-pdm"
            type="button"
            className={`nav-btn ${tab === 'pdm' ? 'active' : ''}`}
            onClick={() => setTab('pdm')}
          >
            <Wrench size={16} />
            예지보전 실시간 진단
          </button>
          <button
            id="nav-pdm-bench"
            type="button"
            className={`nav-btn ${tab === 'pdm-bench' ? 'active' : ''}`}
            onClick={() => setTab('pdm-bench')}
          >
            <BarChart3 size={16} />
            예지보전 벤치마크
          </button>
          <button
            id="nav-control-bench"
            type="button"
            className={`nav-btn ${tab === 'control-bench' ? 'active' : ''}`}
            onClick={() => setTab('control-bench')}
          >
            <ShieldCheck size={16} />
            피지컬 AI 제어 벤치마크
          </button>
        </nav>

        <div className="sidebar-footer">
          <div className="status-row">
            <span>MuJoCo 물리엔진</span>
            <span className={`badge ${benchmarks?.runtime.twin.mujoco_ready ? 'badge-ok' : 'badge-neutral'}`}>
              {benchmarks?.runtime.twin.mujoco_ready ? '준비됨' : '대기'}
            </span>
          </div>
          <div className="status-row">
            <span>ONNX 모델</span>
            <span className={`badge ${benchmarks?.runtime.pdm.cmapss_onnx_loaded ? 'badge-ok' : 'badge-neutral'}`}>
              {benchmarks?.runtime.pdm.cmapss_onnx_loaded ? '활성' : '폴백'}
            </span>
          </div>
          <div className="status-row">
            <span>RL 정책</span>
            <span className="mono">
              {benchmarks?.runtime.twin.sac_loaded ? 'SAC/PPO' : 'PD 폴백'}
            </span>
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div>
            <h1 className="page-title">{VIEW_META[tab].title}</h1>
            <p className="page-desc">{VIEW_META[tab].desc}</p>
          </div>
          <span className="badge badge-info mono">
            health_index: {healthIndex.toFixed(2)}
          </span>
        </header>

        <main className="content">
          {errorBanner && <div className="inline-feedback">{errorBanner}</div>}
          {tab === 'twin' && (
            <TwinView
              simResult={simResult}
              loading={simLoading}
              controller={controller}
              seed={seed}
              healthIndex={healthIndex}
              obstacleEnabled={obstacleEnabled}
              onChangeController={setController}
              onChangeSeed={setSeed}
              onChangeHealth={setHealthIndex}
              onChangeObstacle={setObstacleEnabled}
              onRunSimulation={runSimulation}
            />
          )}
          {tab === 'pdm' && (
            <PdmView engines={engines} onApplyHealthToTwin={handleApplyHealthToTwin} />
          )}
          {tab === 'pdm-bench' && <PdmBenchView data={benchmarks} />}
          {tab === 'control-bench' && <ControlBenchView data={benchmarks} />}
        </main>
      </div>
    </div>
  )
}

export default App
