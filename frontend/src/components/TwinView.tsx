import { useEffect, useState } from 'react'
import { Pause, Play, RotateCcw, ShieldAlert, ShieldCheck } from 'lucide-react'
import { CONTROLLER_3D_OPTIONS, CONTROLLER_OPTIONS } from '../api'
import type {
  Controller3DName,
  ControllerName,
  Twin3DSimulateResult,
  TwinSimulateResult,
} from '../types'

interface TwinViewProps {
  mode: '2d' | '3d'
  onChangeMode: (mode: '2d' | '3d') => void
  simResult: TwinSimulateResult | null
  sim3dResult: Twin3DSimulateResult | null
  loading: boolean
  controller: ControllerName
  controller3d: Controller3DName
  seed: number
  healthIndex: number
  massScale: number
  dampingScale: number
  robustCbf: boolean
  obstacleEnabled: boolean
  movingObstacle: boolean
  onChangeController: (c: ControllerName) => void
  onChangeController3d: (c: Controller3DName) => void
  onChangeSeed: (s: number) => void
  onChangeHealth: (h: number) => void
  onChangeMassScale: (m: number) => void
  onChangeDampingScale: (d: number) => void
  onChangeRobustCbf: (enabled: boolean) => void
  onChangeObstacle: (enabled: boolean) => void
  onChangeMovingObstacle: (enabled: boolean) => void
  onRunSimulation: (
    overrides?: Partial<{
      controller: ControllerName
      healthIndex: number
      massScale: number
      dampingScale: number
      robustCbf: boolean
    }>,
  ) => void
  onRunSimulation3D: (
    overrides?: Partial<{
      controller: Controller3DName
      healthIndex: number
      massScale: number
      dampingScale: number
      robustCbf: boolean
      movingObstacle: boolean
    }>,
  ) => void
}

// 2D 월드 좌표(m) -> SVG 픽셀 변환
const SVG_W = 540
const SVG_H = 520
const SCALE_2D = 310
const ORIGIN_2D_X = 150
const ORIGIN_2D_Y = 265

function toSvg2D(xy: [number, number]): [number, number] {
  return [ORIGIN_2D_X + xy[0] * SCALE_2D, ORIGIN_2D_Y - xy[1] * SCALE_2D]
}

// 3D 아이소메트릭 투영(m) -> SVG 픽셀 변환
const ISO_SCALE = 250
const ISO_OX = 165
const ISO_OY = 310

function iso3d(xyz: [number, number, number]): [number, number] {
  const [x, y, z] = xyz
  return [
    ISO_OX + (x * 0.86 - y * 0.62) * ISO_SCALE,
    ISO_OY + (x * 0.34 + y * 0.42 - z * 0.96) * ISO_SCALE,
  ]
}

export function TwinView({
  mode,
  onChangeMode,
  simResult,
  sim3dResult,
  loading,
  controller,
  controller3d,
  seed,
  healthIndex,
  massScale,
  dampingScale,
  robustCbf,
  obstacleEnabled,
  movingObstacle,
  onChangeController,
  onChangeController3d,
  onChangeSeed,
  onChangeHealth,
  onChangeMassScale,
  onChangeDampingScale,
  onChangeRobustCbf,
  onChangeObstacle,
  onChangeMovingObstacle,
  onRunSimulation,
  onRunSimulation3D,
}: TwinViewProps) {
  const [frameIdx, setFrameIdx] = useState(0)
  const [playing, setPlaying] = useState(true)

  const activeFrames = mode === '3d' ? (sim3dResult?.frames ?? []) : (simResult?.frames ?? [])
  const maxIdx = Math.max(0, activeFrames.length - 1)
  const activeResultKey = mode === '3d' ? sim3dResult : simResult

  useEffect(() => {
    setFrameIdx(0)
    setPlaying(true)
  }, [activeResultKey, mode])

  useEffect(() => {
    if (!playing || activeFrames.length <= 1) return
    const timer = window.setInterval(() => {
      setFrameIdx((prev) => {
        if (prev >= maxIdx) {
          setPlaying(false)
          return maxIdx
        }
        return prev + 1
      })
    }, 28)
    return () => window.clearInterval(timer)
  }, [playing, activeFrames.length, maxIdx])

  const clampedIdx = Math.min(frameIdx, maxIdx)
  const cur2d = mode === '2d' ? (simResult?.frames[clampedIdx] ?? null) : null
  const cur3d = mode === '3d' ? (sim3dResult?.frames[clampedIdx] ?? null) : null
  const sum = mode === '3d' ? sim3dResult?.summary : simResult?.summary
  const curViolated = mode === '3d' ? Boolean(cur3d?.violated) : Boolean(cur2d?.violated)
  const curIntervened = mode === '3d' ? Boolean(cur3d?.cbf_intervened) : Boolean(cur2d?.cbf_intervened)

  // 2D 좌표 계산
  const [bx, by] = toSvg2D([0, 0])
  const [ex, ey] = cur2d ? toSvg2D(cur2d.elbow) : [bx, by]
  const [eex, eey] = cur2d ? toSvg2D(cur2d.ee) : [bx, by]
  const [tx, ty] = simResult ? toSvg2D(simResult.target_pos) : [bx + 150, by - 100]
  const [ox, oy] = simResult ? toSvg2D(simResult.obstacle_pos) : [bx + 180, by]
  const trail2d = (simResult?.frames ?? [])
    .slice(0, clampedIdx + 1)
    .map((f) => {
      const [px, py] = toSvg2D(f.ee)
      return `${px.toFixed(1)},${py.toFixed(1)}`
    })
    .join(' ')

  // 3D 아이소메트릭 좌표 계산
  const [b3x, b3y] = iso3d([0, 0, 0])
  const [shx, shy] = cur3d ? iso3d(cur3d.shoulder) : iso3d([0, 0, 0.3])
  const [el3x, el3y] = cur3d ? iso3d(cur3d.elbow) : iso3d([0.42, 0, 0.3])
  const [ee3x, ee3y] = cur3d ? iso3d(cur3d.ee) : iso3d([0.8, 0, 0.3])
  const [ee3fx, ee3fy] = cur3d ? iso3d([cur3d.ee[0], cur3d.ee[1], 0]) : iso3d([0.8, 0, 0])
  const [t3x, t3y] = sim3dResult ? iso3d(sim3dResult.target_pos) : iso3d([0.52, 0.36, 0.48])
  const [t3fx, t3fy] = sim3dResult
    ? iso3d([sim3dResult.target_pos[0], sim3dResult.target_pos[1], 0])
    : iso3d([0.52, 0.36, 0])
  const [o3x, o3y] = cur3d ? iso3d(cur3d.obstacle_pos) : iso3d([0.62, 0, 0.4])
  const [o3fx, o3fy] = cur3d
    ? iso3d([cur3d.obstacle_pos[0], cur3d.obstacle_pos[1], 0])
    : iso3d([0.62, 0, 0])

  const trail3d = (sim3dResult?.frames ?? [])
    .slice(0, clampedIdx + 1)
    .map((f) => {
      const [px, py] = iso3d(f.ee)
      return `${px.toFixed(1)},${py.toFixed(1)}`
    })
    .join(' ')

  const obsTrail3d = (sim3dResult?.frames ?? [])
    .map((f) => {
      const [px, py] = iso3d(f.obstacle_pos)
      return `${px.toFixed(1)},${py.toFixed(1)}`
    })
    .join(' ')

  const floorX = [-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
  const floorY = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="btn-row" role="tablist" aria-label="시뮬레이션 모드 선택">
        <button
          id="btn-mode-2d"
          type="button"
          role="tab"
          aria-selected={mode === '2d'}
          className={`btn btn-sm ${mode === '2d' ? 'btn-primary' : ''}`}
          onClick={() => onChangeMode('2d')}
        >
          2D 평면 (2-DOF)
        </button>
        <button
          id="btn-mode-3d"
          type="button"
          role="tab"
          aria-selected={mode === '3d'}
          className={`btn btn-sm ${mode === '3d' ? 'btn-primary' : ''}`}
          onClick={() => onChangeMode('3d')}
        >
          3D 공간 · 이동 장애물 (3-DOF)
        </button>
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">목표 도달 결과</div>
          <div className="kpi-value">
            {sum ? (sum.success ? '도달 성공' : '미도달') : '-'}
          </div>
          <div className="kpi-sub mono">
            {sum ? `최종 오차 ${sum.final_dist_m.toFixed(3)}m` : '시뮬레이션 대기'}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">안전 구역 위반</div>
          <div className="kpi-value" style={{ color: sum?.ever_violated ? 'var(--danger)' : 'var(--ok)' }}>
            {sum ? `${sum.violation_steps} 스텝` : '-'}
          </div>
          <div className="kpi-sub mono">
            {sum ? `최소 이격 ${sum.min_clearance_m.toFixed(4)}m` : '-'}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">HOCBF 개입률</div>
          <div className="kpi-value mono">
            {sum ? `${(sum.cbf_intervention_rate * 100).toFixed(1)}%` : '-'}
          </div>
          <div className="kpi-sub mono">
            {sum ? `에너지 ${sum.energy_j.toFixed(2)} J` : '-'}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">제어 루프 지연 (p99)</div>
          <div className="kpi-value mono">
            {sum ? `${sum.control_latency_p99_ms.toFixed(3)}ms` : '-'}
          </div>
          <div className="kpi-sub">100Hz 제어 주기 예산: 10.0ms</div>
        </div>
      </div>

      <div className="twin-layout">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">
                {mode === '3d'
                  ? 'MuJoCo 3자유도 공간 로봇팔 (아이소메트릭 투영)'
                  : 'MuJoCo 2자유도 로봇팔 작업셀 (XY 평면 투영)'}
              </h2>
              <p className="panel-sub">
                {mode === '3d'
                  ? `링크1 0.42m · 링크2 0.38m · 장애물 ${sim3dResult?.obs_radius ?? 0.11}m · 바닥 z >= ${sim3dResult?.floor_z_min ?? 0.08}m · 시드 ${sim3dResult?.seed ?? seed} · 질량 ${((sim3dResult?.mass_scale ?? massScale) * 100).toFixed(0)}% · 감쇠 ${((sim3dResult?.damping_scale ?? dampingScale) * 100).toFixed(0)}%`
                  : `링크1 0.45m · 링크2 0.40m · 장애물 ${simResult?.obs_radius ?? 0.10}m · 시드 ${simResult?.seed ?? seed} · 질량 ${((simResult?.mass_scale ?? massScale) * 100).toFixed(0)}% · 감쇠 ${((simResult?.damping_scale ?? dampingScale) * 100).toFixed(0)}%`}
              </p>
            </div>
            {(cur2d || cur3d) && (
              <span className={`badge ${curViolated ? 'badge-danger' : curIntervened ? 'badge-warn' : 'badge-ok'}`}>
                {curViolated ? (
                  <>
                    <ShieldAlert size={12} style={{ marginRight: 4 }} />
                    안전 위반
                  </>
                ) : curIntervened ? (
                  mode === '3d' ? '시간가변 HOCBF 보정 중' : 'HOCBF 토크 보정 중'
                ) : (
                  <>
                    <ShieldCheck size={12} style={{ marginRight: 4 }} />
                    안전 영역 유지
                  </>
                )}
              </span>
            )}
          </div>
          {(() => {
            const activeRes = mode === '3d' ? sim3dResult : simResult
            if (!activeRes?.fallback_used) return null
            return (
              <div className="inline-feedback" style={{ margin: '0 16px 8px' }}>
                대체 실행: 요청 정책 {activeRes.requested_controller ?? activeRes.controller} → 실제 실행{' '}
                {activeRes.executed_controller ?? activeRes.controller}
                {activeRes.fallback_reason ? ` (${activeRes.fallback_reason})` : ''}
              </div>
            )
          })()}
          <div className="panel-body">
            <div className="canvas-frame">
              {mode === '2d' ? (
                <svg className="arm-svg" viewBox={`0 0 ${SVG_W} ${SVG_H}`} role="img" aria-label="MuJoCo 2D 로봇팔 궤적">
                  <rect x="0" y="0" width={SVG_W} height={SVG_H} fill="#f8fafc" rx="8" />
                  {[-0.5, 0, 0.25, 0.5, 0.75, 1.0].map((v) => {
                    const [gx] = toSvg2D([v, 0])
                    return <line key={`vx-${v}`} x1={gx} y1={0} x2={gx} y2={SVG_H} stroke="#e2e8f0" strokeWidth="1" />
                  })}
                  {[-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75].map((v) => {
                    const [, gy] = toSvg2D([0, v])
                    return <line key={`hy-${v}`} x1={0} y1={gy} x2={SVG_W} y2={gy} stroke="#e2e8f0" strokeWidth="1" />
                  })}

                  <circle cx={bx} cy={by} r={0.85 * SCALE_2D} fill="none" stroke="#cbd5e1" strokeDasharray="6 6" strokeWidth="1.2" />
                  <circle cx={bx} cy={by} r={0.45 * SCALE_2D} fill="none" stroke="#e2e8f0" strokeDasharray="3 5" strokeWidth="1" />

                  {simResult?.obstacle_enabled && (
                    <g>
                      <circle cx={ox} cy={oy} r={simResult.safe_radius * SCALE_2D} fill="rgba(185, 28, 28, 0.10)" stroke="#b91c1c" strokeDasharray="5 4" strokeWidth="1.6" />
                      <circle cx={ox} cy={oy} r={simResult.obs_radius * SCALE_2D} fill="rgba(185, 28, 28, 0.32)" stroke="#991b1b" strokeWidth="1.5" />
                      <text x={ox} y={oy + 4} textAnchor="middle" fontSize="11" fontWeight="600" fill="#7f1d1d">
                        금지 구역
                      </text>
                    </g>
                  )}

                  <circle cx={tx} cy={ty} r={0.055 * SCALE_2D} fill="rgba(4, 120, 87, 0.16)" stroke="#047857" strokeWidth="1.8" />
                  <circle cx={tx} cy={ty} r={5} fill="#047857" />
                  <text x={tx + 12} y={ty - 10} fontSize="11" fontWeight="600" fill="#065f46">
                    목표 지점
                  </text>

                  {trail2d && (
                    <polyline
                      points={trail2d}
                      fill="none"
                      stroke={sum?.ever_violated ? '#dc2626' : '#0f3d66'}
                      strokeWidth="2.2"
                      strokeOpacity="0.65"
                    />
                  )}

                  <line x1={bx} y1={by} x2={ex} y2={ey} stroke="#1e3a5f" strokeWidth="13" strokeLinecap="round" />
                  <line x1={ex} y1={ey} x2={eex} y2={eey} stroke="#2b6cb0" strokeWidth="10" strokeLinecap="round" />
                  <circle cx={bx} cy={by} r={11} fill="#0f172a" />
                  <circle cx={ex} cy={ey} r={7.5} fill="#334155" stroke="#ffffff" strokeWidth="2" />
                  <circle
                    cx={eex}
                    cy={eey}
                    r={7}
                    fill={curViolated ? '#dc2626' : curIntervened ? '#d97706' : '#047857'}
                    stroke="#ffffff"
                    strokeWidth="2"
                  />
                </svg>
              ) : (
                <svg className="arm-svg" viewBox={`0 0 ${SVG_W} ${SVG_H}`} role="img" aria-label="MuJoCo 3D 로봇팔 궤적">
                  <rect x="0" y="0" width={SVG_W} height={SVG_H} fill="#f8fafc" rx="8" />

                  {/* 작업대 바닥 격자 (z=0 평면) */}
                  {floorX.map((x) => {
                    const [x1, y1] = iso3d([x, floorY[0], 0])
                    const [x2, y2] = iso3d([x, floorY[floorY.length - 1], 0])
                    return <line key={`fx-${x}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#e2e8f0" strokeWidth="1" />
                  })}
                  {floorY.map((y) => {
                    const [x1, y1] = iso3d([floorX[0], y, 0])
                    const [x2, y2] = iso3d([floorX[floorX.length - 1], y, 0])
                    return <line key={`fy-${y}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#e2e8f0" strokeWidth="1" />
                  })}

                  {/* 좌표축 표시 */}
                  {(() => {
                    const [ax0, ay0] = iso3d([-0.2, -0.6, 0])
                    const [axx, axy] = iso3d([0.1, -0.6, 0])
                    const [ayx, ayy] = iso3d([-0.2, -0.3, 0])
                    const [azx, azy] = iso3d([-0.2, -0.6, 0.3])
                    return (
                      <g fontSize="10" fontWeight="600">
                        <line x1={ax0} y1={ay0} x2={axx} y2={axy} stroke="#dc2626" strokeWidth="1.5" />
                        <text x={axx + 4} y={axy + 3} fill="#b91c1c">+X</text>
                        <line x1={ax0} y1={ay0} x2={ayx} y2={ayy} stroke="#047857" strokeWidth="1.5" />
                        <text x={ayx - 16} y={ayy + 10} fill="#047857">+Y</text>
                        <line x1={ax0} y1={ay0} x2={azx} y2={azy} stroke="#1d4ed8" strokeWidth="1.5" />
                        <text x={azx - 6} y={azy - 5} fill="#1d4ed8">+Z</text>
                      </g>
                    )
                  })()}

                  {/* 바닥 투영 수직 보조선 */}
                  {sim3dResult?.obstacle_enabled && (
                    <g>
                      {sim3dResult.moving_obstacle && obsTrail3d && (
                        <polyline points={obsTrail3d} fill="none" stroke="#b91c1c" strokeDasharray="4 4" strokeWidth="1.2" strokeOpacity="0.45" />
                      )}
                      <line x1={o3x} y1={o3y} x2={o3fx} y2={o3fy} stroke="#b91c1c" strokeDasharray="3 3" strokeWidth="1" strokeOpacity="0.5" />
                      <ellipse cx={o3fx} cy={o3fy} rx={(sim3dResult.obs_radius * ISO_SCALE) * 0.72} ry={(sim3dResult.obs_radius * ISO_SCALE) * 0.32} fill="rgba(185, 28, 28, 0.14)" />
                      <circle cx={o3x} cy={o3y} r={sim3dResult.safe_radius * ISO_SCALE} fill="rgba(185, 28, 28, 0.10)" stroke="#b91c1c" strokeDasharray="5 4" strokeWidth="1.5" />
                      <circle cx={o3x} cy={o3y} r={sim3dResult.obs_radius * ISO_SCALE} fill="rgba(185, 28, 28, 0.30)" stroke="#991b1b" strokeWidth="1.4" />
                      <text x={o3x} y={o3y + 4} textAnchor="middle" fontSize="10" fontWeight="600" fill="#7f1d1d">
                        이동 장애물
                      </text>
                    </g>
                  )}

                  {/* 목표 지점 및 바닥 투영 */}
                  <line x1={t3x} y1={t3y} x2={t3fx} y2={t3fy} stroke="#047857" strokeDasharray="3 3" strokeWidth="1" strokeOpacity="0.5" />
                  <ellipse cx={t3fx} cy={t3fy} rx={10} ry={4.5} fill="rgba(4, 120, 87, 0.18)" />
                  <circle cx={t3x} cy={t3y} r={0.065 * ISO_SCALE} fill="rgba(4, 120, 87, 0.16)" stroke="#047857" strokeWidth="1.6" />
                  <circle cx={t3x} cy={t3y} r={4.5} fill="#047857" />
                  <text x={t3x + 10} y={t3y - 8} fontSize="11" fontWeight="600" fill="#065f46">
                    목표 (z={sim3dResult?.target_pos[2].toFixed(2) ?? '0.48'}m)
                  </text>

                  {/* 엔드이펙터 3D 이동 궤적 */}
                  {trail3d && (
                    <polyline
                      points={trail3d}
                      fill="none"
                      stroke={sum?.ever_violated ? '#dc2626' : '#0f3d66'}
                      strokeWidth="2.1"
                      strokeOpacity="0.68"
                    />
                  )}

                  {/* EE 바닥 수직 보조선 */}
                  <line x1={ee3x} y1={ee3y} x2={ee3fx} y2={ee3fy} stroke="#0f3d66" strokeDasharray="2 3" strokeWidth="1" strokeOpacity="0.45" />
                  <ellipse cx={ee3fx} cy={ee3fy} rx={7} ry={3.2} fill="rgba(15, 61, 102, 0.2)" />

                  {/* 고정 베이스 기둥 -> 어깨 -> 팔꿈치 -> EE */}
                  <line x1={b3x} y1={b3y} x2={shx} y2={shy} stroke="#0f172a" strokeWidth="18" strokeLinecap="round" />
                  <line x1={shx} y1={shy} x2={el3x} y2={el3y} stroke="#1e3a5f" strokeWidth="12" strokeLinecap="round" />
                  <line x1={el3x} y1={el3y} x2={ee3x} y2={ee3y} stroke="#2b6cb0" strokeWidth="9" strokeLinecap="round" />

                  <ellipse cx={b3x} cy={b3y} rx={16} ry={7} fill="#0f172a" />
                  <circle cx={shx} cy={shy} r={8.5} fill="#334155" stroke="#ffffff" strokeWidth="2" />
                  <circle cx={el3x} cy={el3y} r={6.5} fill="#334155" stroke="#ffffff" strokeWidth="2" />
                  <circle
                    cx={ee3x}
                    cy={ee3y}
                    r={6.5}
                    fill={curViolated ? '#dc2626' : curIntervened ? '#d97706' : '#047857'}
                    stroke="#ffffff"
                    strokeWidth="2"
                  />
                </svg>
              )}
            </div>

            <div className="playback-bar">
              <button
                id="btn-twin-play"
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  if (clampedIdx >= maxIdx) setFrameIdx(0)
                  setPlaying((p) => !p)
                }}
              >
                {playing ? <Pause size={14} /> : <Play size={14} />}
                {playing ? '일시정지' : '재생'}
              </button>
              <button
                id="btn-twin-reset"
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setFrameIdx(0)
                  setPlaying(false)
                }}
              >
                <RotateCcw size={14} />
              </button>
              <input
                type="range"
                min={0}
                max={maxIdx}
                value={clampedIdx}
                onChange={(e) => {
                  setPlaying(false)
                  setFrameIdx(Number(e.target.value))
                }}
                aria-label="시뮬레이션 스텝 탐색"
              />
              <span className="mono" style={{ fontSize: 12, minWidth: 68, textAlign: 'right' }}>
                {clampedIdx} / {maxIdx}
              </span>
            </div>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">제어기 · 강건성 · 열화 설정</h2>
              <p className="panel-sub">PdM 건강도(health_index)와 질량 오차를 동역학에 반영합니다.</p>
            </div>
          </div>
          <div className="panel-body controls-stack">
            <div className="field">
              <label htmlFor="select-controller" className="field-row">
                <span>{mode === '3d' ? '3D 제어기 선택' : '2D 제어기 선택'}</span>
                <span className="mono">{mode === '3d' ? controller3d : controller}</span>
              </label>
              {mode === '2d' ? (
                <select
                  id="select-controller"
                  value={controller}
                  onChange={(e) => onChangeController(e.target.value as ControllerName)}
                >
                  {CONTROLLER_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              ) : (
                <select
                  id="select-controller"
                  value={controller3d}
                  onChange={(e) => onChangeController3d(e.target.value as Controller3DName)}
                >
                  {CONTROLLER_3D_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              )}
            </div>

            <div className="field">
              <label htmlFor="input-health" className="field-row">
                <span>설비 건강도 (health_index)</span>
                <span className="mono">{healthIndex.toFixed(2)}</span>
              </label>
              <input
                id="input-health"
                type="range"
                min={0.2}
                max={1.0}
                step={0.05}
                value={healthIndex}
                onChange={(e) => onChangeHealth(Number(e.target.value))}
              />
              <div className="btn-row">
                <button type="button" className="btn btn-sm" onClick={() => onChangeHealth(1.0)}>
                  정상 (1.00)
                </button>
                <button
                  id="btn-health-degraded"
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onChangeHealth(0.45)}
                >
                  저수명 연동 (0.45)
                </button>
              </div>
            </div>

            <div className="field">
              <label htmlFor="input-mass-scale" className="field-row">
                <span>Sim-to-Real 질량 변동 (mass_scale)</span>
                <span className="mono">{massScale.toFixed(2)}x</span>
              </label>
              <input
                id="input-mass-scale"
                type="range"
                min={0.7}
                max={1.3}
                step={0.05}
                value={massScale}
                onChange={(e) => onChangeMassScale(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label htmlFor="input-damping-scale" className="field-row">
                <span>Sim-to-Real 감쇠 변동 (damping_scale)</span>
                <span className="mono">{dampingScale.toFixed(2)}x</span>
              </label>
              <input
                id="input-damping-scale"
                type="range"
                min={0.7}
                max={1.3}
                step={0.05}
                value={dampingScale}
                onChange={(e) => onChangeDampingScale(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label htmlFor="input-seed" className="field-row">
                <span>평가 시나리오 시드</span>
              </label>
              <input
                id="input-seed"
                type="number"
                min={0}
                max={100000}
                value={seed}
                onChange={(e) => onChangeSeed(Number(e.target.value) || 0)}
              />
            </div>

            <label className="checkbox-row">
              <input
                id="chk-obstacle"
                type="checkbox"
                checked={obstacleEnabled}
                onChange={(e) => onChangeObstacle(e.target.checked)}
              />
              안전 금지 구역 활성화
            </label>

            {mode === '3d' && (
              <label className="checkbox-row">
                <input
                  id="chk-moving-obstacle"
                  type="checkbox"
                  checked={movingObstacle}
                  onChange={(e) => onChangeMovingObstacle(e.target.checked)}
                />
                이동 장애물 (3D 정현파 궤도)
              </label>
            )}

            <label className="checkbox-row">
              <input
                id="chk-robust-cbf"
                type="checkbox"
                checked={robustCbf}
                onChange={(e) => onChangeRobustCbf(e.target.checked)}
              />
              강건 HOCBF (명목 모델 분리 · 외란 여유)
            </label>

            <button
              id="btn-run-sim"
              type="button"
              className="btn btn-primary"
              disabled={loading}
              onClick={() => (mode === '3d' ? onRunSimulation3D() : onRunSimulation())}
            >
              {loading ? 'MuJoCo 실행 중...' : mode === '3d' ? '3D 시뮬레이션 실행' : '시뮬레이션 실행'}
            </button>

            {mode === '2d' ? (
              <div className="btn-row">
                <button
                  id="btn-quick-pd-raw"
                  type="button"
                  className="btn btn-sm"
                  disabled={loading}
                  onClick={() => {
                    onChangeController('pd_ik_raw')
                    onRunSimulation({ controller: 'pd_ik_raw' })
                  }}
                >
                  PD Raw
                </button>
                <button
                  id="btn-quick-ppo-inloop"
                  type="button"
                  className="btn btn-sm"
                  disabled={loading}
                  onClick={() => {
                    onChangeController('ppo_inloop_cbf')
                    onRunSimulation({ controller: 'ppo_inloop_cbf' })
                  }}
                >
                  CBF 내장 PPO
                </button>
                <button
                  id="btn-quick-sac-cbf"
                  type="button"
                  className="btn btn-sm"
                  disabled={loading}
                  onClick={() => {
                    onChangeController('sac_cbf')
                    onRunSimulation({ controller: 'sac_cbf' })
                  }}
                >
                  SAC + HOCBF
                </button>
              </div>
            ) : (
              <div className="btn-row">
                <button
                  id="btn-quick-3d-pd-raw"
                  type="button"
                  className="btn btn-sm"
                  disabled={loading}
                  onClick={() => {
                    onChangeController3d('pd3d_raw')
                    onRunSimulation3D({ controller: 'pd3d_raw' })
                  }}
                >
                  3D PD Raw
                </button>
                <button
                  id="btn-quick-3d-sac-cbf"
                  type="button"
                  className="btn btn-sm"
                  disabled={loading}
                  onClick={() => {
                    onChangeController3d('sac3d_cbf')
                    onRunSimulation3D({ controller: 'sac3d_cbf' })
                  }}
                >
                  3D SAC + HOCBF
                </button>
              </div>
            )}

            {mode === '2d' && cur2d && (
              <div className="kv-grid" style={{ marginTop: 4 }}>
                <div className="kv-box">
                  <div className="kv-label">현재 이격거리</div>
                  <div className="kv-value mono">{cur2d.clearance_m.toFixed(4)}m</div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">관절 토크 상한 (Nm)</div>
                  <div className="kv-value mono">
                    {simResult ? `${simResult.tau_max[0]} / ${simResult.tau_max[1]}` : '-'}
                  </div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">현재 인가 토크 (Nm)</div>
                  <div className="kv-value mono">
                    {cur2d.tau[0].toFixed(1)} / {cur2d.tau[1].toFixed(1)}
                  </div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">관절 각도 (rad)</div>
                  <div className="kv-value mono">
                    {cur2d.q[0].toFixed(2)} / {cur2d.q[1].toFixed(2)}
                  </div>
                </div>
              </div>
            )}

            {mode === '3d' && cur3d && (
              <div className="kv-grid" style={{ marginTop: 4 }}>
                <div className="kv-box">
                  <div className="kv-label">현재 이격거리</div>
                  <div className="kv-value mono">{cur3d.clearance_m.toFixed(4)}m</div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">EE 높이 (z)</div>
                  <div className="kv-value mono">{cur3d.ee[2].toFixed(3)}m</div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">토크 (Nm, 3축)</div>
                  <div className="kv-value mono">
                    {cur3d.tau[0].toFixed(1)} / {cur3d.tau[1].toFixed(1)} / {cur3d.tau[2].toFixed(1)}
                  </div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">관절 각도 (rad)</div>
                  <div className="kv-value mono">
                    {cur3d.q[0].toFixed(2)} / {cur3d.q[1].toFixed(2)} / {cur3d.q[2].toFixed(2)}
                  </div>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  )
}
