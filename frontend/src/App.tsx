import { useCallback, useEffect, useState } from 'react'
import { Activity, BarChart3, Cpu, ShieldCheck, Wrench } from 'lucide-react'
import { api } from './api'
import { ControlBenchView } from './components/ControlBenchView'
import { PdmBenchView } from './components/PdmBenchView'
import { PdmView } from './components/PdmView'
import { TwinView } from './components/TwinView'
import type {
  BenchmarkBundle,
  Controller3DName,
  ControllerName,
  SampleEngineItem,
  Twin3DSimulateResult,
  TwinSimulateResult,
  ViewTab,
} from './types'

const VIEW_META: Record<ViewTab, { title: string; desc: string }> = {
  twin: {
    title: '디지털 트윈 · 로봇 제어실',
    desc: 'MuJoCo 2D/3D 로봇팔에 PD·PPO·SAC 제어기와 강건·시간가변 HOCBF 안전 필터를 적용해 궤적과 이격거리를 확인합니다.',
  },
  pdm: {
    title: '예지보전 실시간 진단',
    desc: 'NASA C-MAPSS RUL, AI4I 2020, Scania APS 실측 고장 확률을 ONNX Runtime으로 추론하고 health_index를 로봇 시뮬레이션에 연동합니다.',
  },
  'pdm-bench': {
    title: '예지보전 벤치마크',
    desc: 'C-MAPSS 5-Fold(FD001~FD004), AI4I 2020, Scania APS, MetroPT-3(151만 시점) 실측 검증과 ONNX·SHAP·PSI 결과입니다.',
  },
  'control-bench': {
    title: '피지컬 AI 제어 벤치마크',
    desc: '정상/열화(health=0.45), Sim-to-Real ±20% 섭동, 3-DOF 이동 장애물 조건의 제어기 비교 결과입니다.',
  },
}

export function App() {
  const [tab, setTab] = useState<ViewTab>('twin')
  const [twinMode, setTwinMode] = useState<'2d' | '3d'>('2d')
  const [controller, setController] = useState<ControllerName>('sac_cbf')
  const [controller3d, setController3d] = useState<Controller3DName>('sac3d_dr_cbf')
  const [seed, setSeed] = useState(1003)
  const [healthIndex, setHealthIndex] = useState(1.0)
  const [massScale, setMassScale] = useState(1.0)
  const [dampingScale, setDampingScale] = useState(1.0)
  const [robustCbf, setRobustCbf] = useState(false)
  const [obstacleEnabled, setObstacleEnabled] = useState(true)
  const [movingObstacle, setMovingObstacle] = useState(true)

  const [simResult, setSimResult] = useState<TwinSimulateResult | null>(null)
  const [sim3dResult, setSim3dResult] = useState<Twin3DSimulateResult | null>(null)
  const [simLoading, setSimLoading] = useState(false)
  const [engines, setEngines] = useState<SampleEngineItem[]>([])
  const [benchmarks, setBenchmarks] = useState<BenchmarkBundle | null>(null)
  const [errorBanner, setErrorBanner] = useState<string | null>(null)

  const runSimulation = useCallback(
    async (
      overrides?: Partial<{
        controller: ControllerName
        healthIndex: number
        massScale: number
        dampingScale: number
        robustCbf: boolean
      }>,
    ) => {
      setSimLoading(true)
      setErrorBanner(null)
      try {
        const res = await api.simulateTwin({
          controller: overrides?.controller ?? controller,
          seed,
          health_index: overrides?.healthIndex ?? healthIndex,
          obstacle_enabled: obstacleEnabled,
          mass_scale: overrides?.massScale ?? massScale,
          damping_scale: overrides?.dampingScale ?? dampingScale,
          robust_cbf: overrides?.robustCbf ?? robustCbf,
        })
        setSimResult(res)
      } catch (e) {
        setErrorBanner(e instanceof Error ? e.message : 'MuJoCo 시뮬레이션 호출 오류')
      } finally {
        setSimLoading(false)
      }
    },
    [controller, seed, healthIndex, obstacleEnabled, massScale, dampingScale, robustCbf],
  )

  const runSimulation3D = useCallback(
    async (
      overrides?: Partial<{
        controller: Controller3DName
        healthIndex: number
        massScale: number
        dampingScale: number
        robustCbf: boolean
        movingObstacle: boolean
      }>,
    ) => {
      setSimLoading(true)
      setErrorBanner(null)
      try {
        const res = await api.simulateTwin3D({
          controller: overrides?.controller ?? controller3d,
          seed,
          health_index: overrides?.healthIndex ?? healthIndex,
          obstacle_enabled: obstacleEnabled,
          moving_obstacle: overrides?.movingObstacle ?? movingObstacle,
          mass_scale: overrides?.massScale ?? massScale,
          damping_scale: overrides?.dampingScale ?? dampingScale,
          robust_cbf: overrides?.robustCbf ?? robustCbf,
        })
        setSim3dResult(res)
      } catch (e) {
        setErrorBanner(e instanceof Error ? e.message : 'MuJoCo 3D 시뮬레이션 호출 오류')
      } finally {
        setSimLoading(false)
      }
    },
    [controller3d, seed, healthIndex, obstacleEnabled, movingObstacle, massScale, dampingScale, robustCbf],
  )

  const handleChangeMode = useCallback(
    (nextMode: '2d' | '3d') => {
      setTwinMode(nextMode)
      if (nextMode === '3d') {
        if (!sim3dResult) {
          void runSimulation3D()
        }
      } else if (seed >= 3000 && seed <= 3050) {
        setSeed(1003)
      }
    },
    [seed, sim3dResult, runSimulation3D],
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
        mass_scale: 1.0,
        damping_scale: 1.0,
        robust_cbf: false,
      })
      .then(setSimResult)
      .catch((e) => setErrorBanner(e instanceof Error ? e.message : '초기 시뮬레이션 오류'))
  }, [])

  const handleApplyHealthToTwin = (h: number) => {
    setHealthIndex(h)
    setTab('twin')
    if (twinMode === '3d') {
      void runSimulation3D({ healthIndex: h })
    } else {
      void runSimulation({ healthIndex: h })
    }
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
              {benchmarks?.runtime.twin.sac3d_loaded
                ? '2D+3D'
                : benchmarks?.runtime.twin.sac_loaded
                  ? 'SAC/PPO'
                  : 'PD 폴백'}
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
              mode={twinMode}
              onChangeMode={handleChangeMode}
              simResult={simResult}
              sim3dResult={sim3dResult}
              loading={simLoading}
              controller={controller}
              controller3d={controller3d}
              seed={seed}
              healthIndex={healthIndex}
              massScale={massScale}
              dampingScale={dampingScale}
              robustCbf={robustCbf}
              obstacleEnabled={obstacleEnabled}
              movingObstacle={movingObstacle}
              onChangeController={setController}
              onChangeController3d={setController3d}
              onChangeSeed={setSeed}
              onChangeHealth={setHealthIndex}
              onChangeMassScale={setMassScale}
              onChangeDampingScale={setDampingScale}
              onChangeRobustCbf={setRobustCbf}
              onChangeObstacle={setObstacleEnabled}
              onChangeMovingObstacle={setMovingObstacle}
              onRunSimulation={runSimulation}
              onRunSimulation3D={runSimulation3D}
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
