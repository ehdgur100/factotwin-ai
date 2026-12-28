import type { BenchmarkBundle } from '../types'

interface ControlBenchViewProps {
  data: BenchmarkBundle | null
}

export function ControlBenchView({ data }: ControlBenchViewProps) {
  const phys = data?.phase3_physical_ai
  if (!phys) {
    return (
      <div className="panel">
        <div className="panel-body">피지컬 AI 제어 벤치마크 데이터를 불러오지 못했습니다.</div>
      </div>
    )
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">MuJoCo 제어기 6종 비교 (고정 시드 {phys.environment.eval_episodes}개 에피소드)</h2>
            <p className="panel-sub">
              {phys.environment.engine} · 정상 health={phys.environment.normal_health} 15회 + 열화 health={phys.environment.degraded_health} 15회 · 선정 기준: {phys.selection_rule}
            </p>
          </div>
          <span className="badge badge-ok mono">선정: {phys.selected_controller}</span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>제어기</th>
                <th>설명</th>
                <th>전체 성공률</th>
                <th>정상 / 열화</th>
                <th>안전 위반률</th>
                <th>위반 스텝</th>
                <th>최소 이격(m)</th>
                <th>에너지(J)</th>
                <th>CBF 개입률</th>
                <th>p99(ms)</th>
              </tr>
            </thead>
            <tbody>
              {phys.controllers.map((c) => {
                const win = c.controller === phys.selected_controller
                return (
                  <tr key={c.controller} className={win ? 'row-winner' : ''}>
                    <td className="mono">
                      {c.controller}
                      {win && <span className="badge badge-ok" style={{ marginLeft: 6 }}>선정</span>}
                    </td>
                    <td>{c.label}</td>
                    <td className="mono">{(c.success_rate * 100).toFixed(1)}%</td>
                    <td className="mono">
                      {(c.normal_success_rate * 100).toFixed(1)}% / {(c.degraded_success_rate * 100).toFixed(1)}%
                    </td>
                    <td>
                      <span className={`badge mono ${c.safety_violation_rate === 0 ? 'badge-ok' : 'badge-danger'}`}>
                        {(c.safety_violation_rate * 100).toFixed(1)}%
                      </span>
                    </td>
                    <td className="mono">{c.total_violation_steps}</td>
                    <td className="mono">{c.min_clearance_m.toFixed(4)}</td>
                    <td className="mono">{c.mean_energy_j.toFixed(2)}</td>
                    <td className="mono">{(c.cbf_intervention_rate * 100).toFixed(1)}%</td>
                    <td className="mono">{c.control_latency_p99_ms.toFixed(3)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>

      <div className="two-col-grid">
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">도달 성공률 vs 안전 위반률 비교</h2>
          </div>
          <div className="panel-body hbar-list">
            {phys.controllers.map((c) => (
              <div key={c.controller} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                <div className="hbar-row">
                  <span className="hbar-label mono">{c.controller} (성공)</span>
                  <div className="hbar-track">
                    <div className="hbar-fill ok" style={{ width: `${Math.max(1, c.success_rate * 100)}%` }} />
                  </div>
                  <span className="hbar-value mono">{(c.success_rate * 100).toFixed(1)}%</span>
                </div>
                <div className="hbar-row">
                  <span className="hbar-label mono">{c.controller} (위반)</span>
                  <div className="hbar-track">
                    <div className="hbar-fill danger" style={{ width: `${Math.max(1, c.safety_violation_rate * 100)}%` }} />
                  </div>
                  <span className="hbar-value mono">{(c.safety_violation_rate * 100).toFixed(1)}%</span>
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">학습 및 구조 요약 (ADR-003)</h2>
          </div>
          <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div className="kv-grid">
              <div className="kv-box">
                <div className="kv-label">PPO 학습 스텝 / 시간</div>
                <div className="kv-value mono">
                  {phys.training.ppo_timesteps.toLocaleString('ko-KR')} / {phys.training.ppo_train_sec}초
                </div>
              </div>
              <div className="kv-box">
                <div className="kv-label">SAC 학습 스텝 / 시간</div>
                <div className="kv-value mono">
                  {phys.training.sac_timesteps.toLocaleString('ko-KR')} / {phys.training.sac_train_sec}초
                </div>
              </div>
              <div className="kv-box">
                <div className="kv-label">장애물 / 안전 반경</div>
                <div className="kv-value mono">
                  {phys.environment.obstacle_radius_m}m / {phys.environment.safe_radius_m}m
                </div>
              </div>
              <div className="kv-box">
                <div className="kv-label">전체 평가 소요</div>
                <div className="kv-value mono">{phys.total_time_sec}초</div>
              </div>
            </div>
            <p className="panel-sub" style={{ fontSize: 13, color: 'var(--ink-secondary)', margin: 0 }}>
              작업공간 PD 제어기(pd_ik_raw)는 직선 경로로 장애물을 관통합니다. HOCBF 필터(pd_ik_cbf)를 붙이면 안전 위반은 막지만 장애물 뒤 국소 평형점에 멈춥니다. RL 정책과 HOCBF를 결합하면 우회 경로 계획과 실시간 토크 제약 보정을 동시에 적용할 수 있습니다.
            </p>
          </div>
        </section>
      </div>

      {data?.phase5_robustness && (() => {
        const rob = data.phase5_robustness!
        return (
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Phase 5: Sim-to-Real ±20% 강건성 & CBF 내장 학습 PPO 비교</h2>
                <p className="panel-sub">
                  5개 동역학 섭동 조건 × 30시드 = 150 에피소드/제어기 (명목 모델 분리 · 강건 여유 d={rob.robust_cbf_params.robust_disturbance_bound}, +{rob.robust_cbf_params.extra_margin_m * 100}cm)
                </p>
              </div>
              <span className="badge badge-info mono">PPO 내장 {rob.inloop_ppo_timesteps.toLocaleString('ko-KR')} steps</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>제어기</th>
                    <th>설명</th>
                    <th>전체 성공률(150회)</th>
                    <th>위반률</th>
                    <th>위반 스텝</th>
                    <th>최소 이격(m)</th>
                    <th>평균 에너지(J)</th>
                    <th>최대 p99(ms)</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.values(rob.controllers).map((c) => {
                    const a = c.aggregate
                    const ok = a.safety_violation_rate === 0 && a.success_rate >= 0.85
                    return (
                      <tr key={c.controller} className={ok ? 'row-winner' : ''}>
                        <td className="mono">{c.controller}</td>
                        <td>{c.label}</td>
                        <td className="mono">{(a.success_rate * 100).toFixed(1)}%</td>
                        <td>
                          <span className={`badge mono ${a.safety_violation_rate === 0 ? 'badge-ok' : 'badge-danger'}`}>
                            {(a.safety_violation_rate * 100).toFixed(1)}%
                          </span>
                        </td>
                        <td className="mono">{a.total_violation_steps}</td>
                        <td className="mono">{a.min_clearance_m.toFixed(4)}</td>
                        <td className="mono">{a.mean_energy_j.toFixed(2)}</td>
                        <td className="mono">{a.control_latency_p99_ms.toFixed(3)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </section>
        )
      })()}

      {data?.phase5_3d_moving && (() => {
        const b3 = data.phase5_3d_moving!
        return (
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Phase 5: 3-DOF 공간 로봇팔 + 이동 장애물 회피 (시간가변 HOCBF)</h2>
                <p className="panel-sub">
                  {b3.environment.engine} · 안전 반경 {b3.environment.safe_radius_m}m · 바닥 z≥{b3.environment.floor_z_min_m}m · {b3.environment.eval_episodes}개 에피소드
                </p>
              </div>
              <span className="badge badge-ok mono">3D 선정: {b3.selected_controller}</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>제어기</th>
                    <th>설명</th>
                    <th>전체 성공률</th>
                    <th>정상 / 열화</th>
                    <th>안전 위반률</th>
                    <th>위반 스텝</th>
                    <th>최소 이격(m)</th>
                    <th>에너지(J)</th>
                    <th>p99(ms)</th>
                  </tr>
                </thead>
                <tbody>
                  {b3.controllers.map((c) => {
                    const win = c.controller === b3.selected_controller
                    return (
                      <tr key={c.controller} className={win ? 'row-winner' : ''}>
                        <td className="mono">
                          {c.controller}
                          {win && <span className="badge badge-ok" style={{ marginLeft: 6 }}>선정</span>}
                        </td>
                        <td>{c.label}</td>
                        <td className="mono">{(c.success_rate * 100).toFixed(1)}%</td>
                        <td className="mono">
                          {(c.normal_success_rate * 100).toFixed(1)}% / {(c.degraded_success_rate * 100).toFixed(1)}%
                        </td>
                        <td>
                          <span className={`badge mono ${c.safety_violation_rate === 0 ? 'badge-ok' : 'badge-danger'}`}>
                            {(c.safety_violation_rate * 100).toFixed(1)}%
                          </span>
                        </td>
                        <td className="mono">{c.total_violation_steps}</td>
                        <td className="mono">{c.min_clearance_m.toFixed(4)}</td>
                        <td className="mono">{c.mean_energy_j.toFixed(2)}</td>
                        <td className="mono">{c.control_latency_p99_ms.toFixed(3)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
            {b3.robustness_3d && (
              <div style={{ borderTop: '1px solid var(--border-hairline)' }}>
                <div className="panel-header" style={{ background: 'var(--bg-subtle)' }}>
                  <div>
                    <h3 className="panel-title" style={{ fontSize: 13 }}>
                      3-DOF Sim-to-Real ±20% 동역학 섭동 강건성 (4개 조건 × 30시드 = 120 에피소드)
                    </h3>
                    <p className="panel-sub">
                      명목 모델 분리 · 강건 파라미터 d={b3.robustness_3d.robust_cbf_params.robust_disturbance_bound}, +{b3.robustness_3d.robust_cbf_params.extra_margin_m * 100}cm
                    </p>
                  </div>
                </div>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>제어기</th>
                        <th>설명</th>
                        <th>전체 성공률(120회)</th>
                        <th>위반률</th>
                        <th>위반 스텝</th>
                        <th>최소 이격(m)</th>
                        <th>평균 에너지(J)</th>
                        <th>최대 p99(ms)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.values(b3.robustness_3d.controllers).map((c) => {
                        const a = c.aggregate
                        const ok = a.safety_violation_rate === 0 && a.success_rate >= 0.8
                        return (
                          <tr key={c.controller} className={ok ? 'row-winner' : ''}>
                            <td className="mono">{c.controller}</td>
                            <td>{c.label}</td>
                            <td className="mono">{(a.success_rate * 100).toFixed(1)}%</td>
                            <td>
                              <span className={`badge mono ${a.safety_violation_rate === 0 ? 'badge-ok' : 'badge-danger'}`}>
                                {(a.safety_violation_rate * 100).toFixed(1)}%
                              </span>
                            </td>
                            <td className="mono">{a.total_violation_steps}</td>
                            <td className="mono">{a.min_clearance_m.toFixed(4)}</td>
                            <td className="mono">{a.mean_energy_j.toFixed(2)}</td>
                            <td className="mono">{a.control_latency_p99_ms.toFixed(3)}</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>
        )
      })()}
    </div>
  )
}
