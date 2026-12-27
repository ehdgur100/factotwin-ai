import { useEffect, useState } from 'react'
import { Pause, Play, RotateCcw, ShieldAlert, ShieldCheck } from 'lucide-react'
import { CONTROLLER_OPTIONS } from '../api'
import type { ControllerName, TwinSimulateResult } from '../types'

interface TwinViewProps {
  simResult: TwinSimulateResult | null
  loading: boolean
  controller: ControllerName
  seed: number
  healthIndex: number
  obstacleEnabled: boolean
  onChangeController: (c: ControllerName) => void
  onChangeSeed: (s: number) => void
  onChangeHealth: (h: number) => void
  onChangeObstacle: (enabled: boolean) => void
  onRunSimulation: (overrides?: Partial<{ controller: ControllerName; healthIndex: number }>) => void
}

// 월드 좌표(m, x in [-0.35, 1.05], y in [-0.85, 0.85]) -> SVG 픽셀 변환
const SVG_W = 540
const SVG_H = 520
const SCALE = 310
const ORIGIN_X = 150
const ORIGIN_Y = 265

function toSvg(xy: [number, number]): [number, number] {
  return [ORIGIN_X + xy[0] * SCALE, ORIGIN_Y - xy[1] * SCALE]
}

export function TwinView({
  simResult,
  loading,
  controller,
  seed,
  healthIndex,
  obstacleEnabled,
  onChangeController,
  onChangeSeed,
  onChangeHealth,
  onChangeObstacle,
  onRunSimulation,
}: TwinViewProps) {
  const [frameIdx, setFrameIdx] = useState(0)
  const [playing, setPlaying] = useState(true)

  const frames = simResult?.frames ?? []
  const maxIdx = Math.max(0, frames.length - 1)

  useEffect(() => {
    setFrameIdx(0)
    setPlaying(true)
  }, [simResult])

  useEffect(() => {
    if (!playing || frames.length <= 1) return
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
  }, [playing, frames.length, maxIdx])

  const currentFrame = frames[Math.min(frameIdx, maxIdx)] ?? null
  const [bx, by] = toSvg([0, 0])
  const [ex, ey] = currentFrame ? toSvg(currentFrame.elbow) : [bx, by]
  const [eex, eey] = currentFrame ? toSvg(currentFrame.ee) : [bx, by]
  const [tx, ty] = simResult ? toSvg(simResult.target_pos) : [bx + 150, by - 100]
  const [ox, oy] = simResult ? toSvg(simResult.obstacle_pos) : [bx + 180, by]

  const trailPoints = frames
    .slice(0, frameIdx + 1)
    .map((f) => {
      const [px, py] = toSvg(f.ee)
      return `${px.toFixed(1)},${py.toFixed(1)}`
    })
    .join(' ')

  const sum = simResult?.summary

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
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
              <h2 className="panel-title">MuJoCo 2자유도 로봇팔 작업셀 (XY 평면 투영)</h2>
              <p className="panel-sub">
                링크1 0.45m · 링크2 0.40m · 장애물 반경 {simResult?.obs_radius ?? 0.10}m · 안전 반경 {simResult?.safe_radius ?? 0.14}m
              </p>
            </div>
            {currentFrame && (
              <span className={`badge ${currentFrame.violated ? 'badge-danger' : currentFrame.cbf_intervened ? 'badge-warn' : 'badge-ok'}`}>
                {currentFrame.violated ? (
                  <>
                    <ShieldAlert size={12} style={{ marginRight: 4 }} />
                    안전 위반
                  </>
                ) : currentFrame.cbf_intervened ? (
                  'HOCBF 토크 보정 중'
                ) : (
                  <>
                    <ShieldCheck size={12} style={{ marginRight: 4 }} />
                    안전 영역 유지
                  </>
                )}
              </span>
            )}
          </div>
          <div className="panel-body">
            <div className="canvas-frame">
              <svg className="arm-svg" viewBox={`0 0 ${SVG_W} ${SVG_H}`} role="img" aria-label="MuJoCo 로봇팔 궤적">
                {/* 작업대 격자 */}
                <rect x="0" y="0" width={SVG_W} height={SVG_H} fill="#f8fafc" rx="8" />
                {[-0.5, 0, 0.25, 0.5, 0.75, 1.0].map((v) => {
                  const [gx] = toSvg([v, 0])
                  return (
                    <line
                      key={`vx-${v}`}
                      x1={gx}
                      y1={0}
                      x2={gx}
                      y2={SVG_H}
                      stroke="#e2e8f0"
                      strokeWidth="1"
                    />
                  )
                })}
                {[-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75].map((v) => {
                  const [, gy] = toSvg([0, v])
                  return (
                    <line
                      key={`hy-${v}`}
                      x1={0}
                      y1={gy}
                      x2={SVG_W}
                      y2={gy}
                      stroke="#e2e8f0"
                      strokeWidth="1"
                    />
                  )
                })}

                {/* 팔 도달 가능 외곽선 (r = 0.85m) */}
                <circle
                  cx={bx}
                  cy={by}
                  r={0.85 * SCALE}
                  fill="none"
                  stroke="#cbd5e1"
                  strokeDasharray="6 6"
                  strokeWidth="1.2"
                />
                {/* 팔꿈치 궤도 기준선 (r = 0.45m) */}
                <circle
                  cx={bx}
                  cy={by}
                  r={0.45 * SCALE}
                  fill="none"
                  stroke="#e2e8f0"
                  strokeDasharray="3 5"
                  strokeWidth="1"
                />

                {/* 장애물 및 안전 여유 구역 */}
                {simResult?.obstacle_enabled && (
                  <g>
                    <circle
                      cx={ox}
                      cy={oy}
                      r={simResult.safe_radius * SCALE}
                      fill="rgba(185, 28, 28, 0.10)"
                      stroke="#b91c1c"
                      strokeDasharray="5 4"
                      strokeWidth="1.6"
                    />
                    <circle
                      cx={ox}
                      cy={oy}
                      r={simResult.obs_radius * SCALE}
                      fill="rgba(185, 28, 28, 0.32)"
                      stroke="#991b1b"
                      strokeWidth="1.5"
                    />
                    <text
                      x={ox}
                      y={oy + 4}
                      textAnchor="middle"
                      fontSize="11"
                      fontWeight="600"
                      fill="#7f1d1d"
                    >
                      금지 구역
                    </text>
                  </g>
                )}

                {/* 목표 지점 */}
                <circle
                  cx={tx}
                  cy={ty}
                  r={0.055 * SCALE}
                  fill="rgba(4, 120, 87, 0.16)"
                  stroke="#047857"
                  strokeWidth="1.8"
                />
                <circle cx={tx} cy={ty} r={5} fill="#047857" />
                <text x={tx + 12} y={ty - 10} fontSize="11" fontWeight="600" fill="#065f46">
                  목표 지점
                </text>

                {/* 엔드이펙터 이동 궤적 */}
                {trailPoints && (
                  <polyline
                    points={trailPoints}
                    fill="none"
                    stroke={sum?.ever_violated ? '#dc2626' : '#0f3d66'}
                    strokeWidth="2.2"
                    strokeOpacity="0.65"
                  />
                )}

                {/* 로봇 링크1 & 링크2 */}
                <line
                  x1={bx}
                  y1={by}
                  x2={ex}
                  y2={ey}
                  stroke="#1e3a5f"
                  strokeWidth="13"
                  strokeLinecap="round"
                />
                <line
                  x1={ex}
                  y1={ey}
                  x2={eex}
                  y2={eey}
                  stroke="#2b6cb0"
                  strokeWidth="10"
                  strokeLinecap="round"
                />

                {/* 관절 및 엔드이펙터 */}
                <circle cx={bx} cy={by} r={11} fill="#0f172a" />
                <circle cx={ex} cy={ey} r={7.5} fill="#334155" stroke="#ffffff" strokeWidth="2" />
                <circle
                  cx={eex}
                  cy={eey}
                  r={7}
                  fill={currentFrame?.violated ? '#dc2626' : currentFrame?.cbf_intervened ? '#d97706' : '#047857'}
                  stroke="#ffffff"
                  strokeWidth="2"
                />
              </svg>
            </div>

            <div className="playback-bar">
              <button
                id="btn-twin-play"
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  if (frameIdx >= maxIdx) setFrameIdx(0)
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
                value={frameIdx}
                onChange={(e) => {
                  setPlaying(false)
                  setFrameIdx(Number(e.target.value))
                }}
                aria-label="시뮬레이션 스텝 탐색"
              />
              <span className="mono" style={{ fontSize: 12, minWidth: 68, textAlign: 'right' }}>
                {frameIdx} / {maxIdx}
              </span>
            </div>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">제어기 · 설비 열화 설정</h2>
              <p className="panel-sub">PdM 건강도(health_index)가 액추에이터 토크 상한에 반영됩니다.</p>
            </div>
          </div>
          <div className="panel-body controls-stack">
            <div className="field">
              <label htmlFor="select-controller" className="field-row">
                <span>제어기 선택</span>
                <span className="mono">{controller}</span>
              </label>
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
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onChangeHealth(1.0)}
                >
                  정상 (1.00)
                </button>
                <button
                  id="btn-health-degraded"
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onChangeHealth(0.45)}
                >
                  저수명 엔진 연동 (0.45)
                </button>
              </div>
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
              작업자 안전 금지 구역 활성화
            </label>

            <button
              id="btn-run-sim"
              type="button"
              className="btn btn-primary"
              disabled={loading}
              onClick={() => onRunSimulation()}
            >
              {loading ? 'MuJoCo 실행 중...' : '시뮬레이션 실행'}
            </button>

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
                비교: PD Raw 실행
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
                비교: SAC + HOCBF 실행
              </button>
            </div>

            {currentFrame && (
              <div className="kv-grid" style={{ marginTop: 4 }}>
                <div className="kv-box">
                  <div className="kv-label">현재 이격거리</div>
                  <div className="kv-value mono">{currentFrame.clearance_m.toFixed(4)}m</div>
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
                    {currentFrame.tau[0].toFixed(1)} / {currentFrame.tau[1].toFixed(1)}
                  </div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">관절 각도 (rad)</div>
                  <div className="kv-value mono">
                    {currentFrame.q[0].toFixed(2)} / {currentFrame.q[1].toFixed(2)}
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
