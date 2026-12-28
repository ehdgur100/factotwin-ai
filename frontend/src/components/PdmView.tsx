import { useState } from 'react'
import { ArrowRight, Gauge, Wrench } from 'lucide-react'
import { api } from '../api'
import type { FailurePredictResult, RulPredictResult, SampleEngineItem } from '../types'

interface PdmViewProps {
  engines: SampleEngineItem[]
  onApplyHealthToTwin: (healthIndex: number) => void
}

function riskBadge(level: string): string {
  if (level === '정상') return 'badge badge-ok'
  if (level === '주의' || level === '점검 필요') return 'badge badge-warn'
  return 'badge badge-danger'
}

export function PdmView({ engines, onApplyHealthToTwin }: PdmViewProps) {
  const [selectedEngine, setSelectedEngine] = useState(engines[0]?.engine_id ?? 'ENG-034')
  const [shift, setShift] = useState(0)
  const [rulResult, setRulResult] = useState<RulPredictResult | null>(null)
  const [rulLoading, setRulLoading] = useState(false)

  const [airTemp, setAirTemp] = useState(300.0)
  const [procTemp, setProcTemp] = useState(310.0)
  const [rpm, setRpm] = useState(1450)
  const [torque, setTorque] = useState(48.0)
  const [wear, setWear] = useState(160)
  const [prodType, setProdType] = useState<'L' | 'M' | 'H'>('L')
  const [failResult, setFailResult] = useState<FailurePredictResult | null>(null)
  const [failLoading, setFailLoading] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  const handlePredictRul = async () => {
    setRulLoading(true)
    setErr(null)
    try {
      const res = await api.predictRul(selectedEngine, shift)
      setRulResult(res)
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'RUL 추론 실패')
    } finally {
      setRulLoading(false)
    }
  }

  const handlePredictFailure = async () => {
    setFailLoading(true)
    setErr(null)
    try {
      const res = await api.predictFailure({
        air_temp_k: airTemp,
        process_temp_k: procTemp,
        rotational_speed_rpm: rpm,
        torque_nm: torque,
        tool_wear_min: wear,
        product_type: prodType,
      })
      setFailResult(res)
    } catch (e) {
      setErr(e instanceof Error ? e.message : '고장 확률 추론 실패')
    } finally {
      setFailLoading(false)
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {err && <div className="inline-feedback">{err}</div>}
      <div className="two-col-grid">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">
                <Gauge size={15} />
                NASA C-MAPSS 터보팬 잔여 수명(RUL) 진단
              </h2>
              <p className="panel-sub">FD001~FD004 테스트 엔진 20종 기반 ONNX CatBoost 추론 및 로봇 건강도 연동</p>
            </div>
          </div>
          <div className="panel-body controls-stack">
            <div className="field">
              <label htmlFor="select-engine" className="field-row">
                <span>테스트 엔진 선택</span>
              </label>
              <select
                id="select-engine"
                value={selectedEngine}
                onChange={(e) => setSelectedEngine(e.target.value)}
              >
                {engines.map((eng) => (
                  <option key={eng.engine_id} value={eng.engine_id}>
                    [{eng.subset ?? 'FD001'} · {(eng.regimes ?? 1) > 1 ? `${eng.regimes}개 조건` : '단일'}] {eng.engine_id} (관측 {eng.observed_cycle} / 실제 RUL {eng.true_rul} / {eng.risk_level})
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="input-shift" className="field-row">
                <span>센서 열화 변화량 오프셋</span>
                <span className="mono">{shift >= 0 ? `+${shift.toFixed(2)}` : shift.toFixed(2)}</span>
              </label>
              <input
                id="input-shift"
                type="range"
                min={-0.6}
                max={0.6}
                step={0.05}
                value={shift}
                onChange={(e) => setShift(Number(e.target.value))}
              />
            </div>

            <button
              id="btn-predict-rul"
              type="button"
              className="btn btn-primary"
              disabled={rulLoading}
              onClick={handlePredictRul}
            >
              {rulLoading ? '추론 중...' : 'ONNX RUL 추론 실행'}
            </button>

            {rulResult && (
              <div className="controls-stack" style={{ marginTop: 4 }}>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                  <span className="badge badge-info mono">{rulResult.subset ?? 'FD001'}</span>
                  <span className="badge badge-neutral">
                    {(rulResult.regimes ?? 1) > 1
                      ? `${rulResult.regimes}개 다중 운전조건 (군집 ${rulResult.regime_id ?? 0})`
                      : '단일 운전조건'}
                  </span>
                </div>
                <div className="kv-grid">
                  <div className="kv-box">
                    <div className="kv-label">예측 / 실제 RUL</div>
                    <div className="kv-value mono">
                      {rulResult.predicted_rul.toFixed(1)} / {rulResult.true_rul.toFixed(1)} 사이클
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">상태 / health_index</div>
                    <div className="kv-value" style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                      <span className={riskBadge(rulResult.risk_level)}>{rulResult.risk_level}</span>
                      <span className="mono">{rulResult.health_index.toFixed(3)}</span>
                    </div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">추론 지연시간</div>
                    <div className="kv-value mono">{rulResult.inference_latency_ms.toFixed(4)}ms</div>
                  </div>
                  <div className="kv-box">
                    <div className="kv-label">런타임</div>
                    <div className="kv-value mono" style={{ fontSize: 11 }}>{rulResult.runtime}</div>
                  </div>
                </div>
                <div className="panel-sub">{rulResult.recommended_action}</div>
                <button
                  id="btn-apply-health"
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onApplyHealthToTwin(rulResult.health_index)}
                >
                  이 health_index({rulResult.health_index.toFixed(2)})를 로봇 제어실에 적용
                  <ArrowRight size={14} />
                </button>
              </div>
            )}
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">
                <Wrench size={15} />
                UCI AI4I 2020 밀링 설비 고장 확률 진단
              </h2>
              <p className="panel-sub">물리 피처(온도차, 기계 출력, 마모*토크) 자동 계산 후 ONNX XGBoost 추론</p>
            </div>
          </div>
          <div className="panel-body controls-stack">
            <div className="field">
              <div className="field-row">
                <span>공기 온도 (K)</span>
                <span className="mono">{airTemp.toFixed(1)}</span>
              </div>
              <input type="range" min={295} max={305} step={0.2} value={airTemp} onChange={(e) => setAirTemp(Number(e.target.value))} />
            </div>
            <div className="field">
              <div className="field-row">
                <span>공정 온도 (K)</span>
                <span className="mono">{procTemp.toFixed(1)}</span>
              </div>
              <input type="range" min={305} max={315} step={0.2} value={procTemp} onChange={(e) => setProcTemp(Number(e.target.value))} />
            </div>
            <div className="field">
              <div className="field-row">
                <span>회전속도 (rpm)</span>
                <span className="mono">{rpm}</span>
              </div>
              <input type="range" min={1150} max={2800} step={10} value={rpm} onChange={(e) => setRpm(Number(e.target.value))} />
            </div>
            <div className="field">
              <div className="field-row">
                <span>토크 (Nm)</span>
                <span className="mono">{torque.toFixed(1)}</span>
              </div>
              <input type="range" min={5} max={75} step={0.5} value={torque} onChange={(e) => setTorque(Number(e.target.value))} />
            </div>
            <div className="field">
              <div className="field-row">
                <span>공구 마모 (min)</span>
                <span className="mono">{wear}</span>
              </div>
              <input type="range" min={0} max={250} step={2} value={wear} onChange={(e) => setWear(Number(e.target.value))} />
            </div>
            <div className="field">
              <label htmlFor="select-prod-type" className="field-row">
                <span>제품 등급</span>
              </label>
              <select
                id="select-prod-type"
                value={prodType}
                onChange={(e) => setProdType(e.target.value as 'L' | 'M' | 'H')}
              >
                <option value="L">L (저등급)</option>
                <option value="M">M (중등급)</option>
                <option value="H">H (고등급)</option>
              </select>
            </div>

            <div className="btn-row">
              <button
                id="btn-predict-failure"
                type="button"
                className="btn btn-primary"
                disabled={failLoading}
                onClick={handlePredictFailure}
              >
                {failLoading ? '진단 중...' : 'ONNX 고장 확률 진단'}
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setAirTemp(302.6)
                  setProcTemp(310.6)
                  setRpm(1320)
                  setTorque(62.0)
                  setWear(220)
                  setProdType('L')
                }}
              >
                고위험 조건 입력
              </button>
            </div>

            {failResult && (
              <div className="kv-grid" style={{ marginTop: 4 }}>
                <div className="kv-box">
                  <div className="kv-label">고장 확률</div>
                  <div className="kv-value mono">{(failResult.failure_probability * 100).toFixed(2)}%</div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">판정</div>
                  <div className="kv-value">
                    <span className={riskBadge(failResult.risk_level)}>{failResult.risk_level}</span>
                  </div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">기계 출력 / 온도차</div>
                  <div className="kv-value mono">
                    {failResult.physics_features.mech_power_w.toFixed(0)}W / {failResult.physics_features.temp_diff_k.toFixed(1)}K
                  </div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">추론 지연시간</div>
                  <div className="kv-value mono">{failResult.inference_latency_ms.toFixed(4)}ms</div>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  )
}
