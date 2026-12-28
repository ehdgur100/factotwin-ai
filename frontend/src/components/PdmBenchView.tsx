import type { BenchmarkBundle } from '../types'

interface PdmBenchViewProps {
  data: BenchmarkBundle | null
}

function psiClass(status: string): string {
  if (status === '안정') return 'badge badge-ok'
  if (status === '주의') return 'badge badge-warn'
  return 'badge badge-danger'
}

export function PdmBenchView({ data }: PdmBenchViewProps) {
  const pdm = data?.phase2_pdm
  if (!pdm) {
    return (
      <div className="panel">
        <div className="panel-body">예지보전 벤치마크 데이터를 불러오지 못했습니다.</div>
      </div>
    )
  }

  const cm = pdm.tracks.cmapss_fd001_rul
  const ai = pdm.tracks.ai4i2020_failure
  const servingRows = data?.phase2_serving ? Object.values(data.phase2_serving) : []
  const cmExp = data?.phase2_explain_drift?.cmapss_fd001_rul
  const aiExp = data?.phase2_explain_drift?.ai4i2020_failure

  const cmMaxShap = cmExp?.global_top_10_shap[0]?.mean_abs_shap ?? 1
  const aiMaxShap = aiExp?.global_top_10_shap[0]?.mean_abs_shap ?? 1

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Track 1: NASA C-MAPSS FD001 RUL 회귀 (7종 모델 비교)</h2>
            <p className="panel-sub">
              선정 기준: VAL RMSE 최소 · 테스트 {cm.test_last_engines}대 마지막 관측 시점 · 피처 {cm.feature_count}개
            </p>
          </div>
          <span className="badge badge-ok mono">선정: {cm.best_model}</span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>모델</th>
                <th>계열</th>
                <th>VAL RMSE</th>
                <th>TEST RMSE</th>
                <th>MAE</th>
                <th>R2</th>
                <th>PHM08 점수</th>
                <th>조기/지연</th>
                <th>학습(초)</th>
                <th>p99(ms)</th>
              </tr>
            </thead>
            <tbody>
              {[...cm.models]
                .sort((a, b) => a.rmse - b.rmse)
                .map((m) => {
                  const win = m.model === cm.best_model
                  return (
                    <tr key={m.model} className={win ? 'row-winner' : ''}>
                      <td className="mono">
                        {m.model}
                        {win && <span className="badge badge-ok" style={{ marginLeft: 6 }}>선정</span>}
                      </td>
                      <td>{m.family}</td>
                      <td className="mono">{m.val_rmse.toFixed(4)}</td>
                      <td className="mono">{m.rmse.toFixed(4)}</td>
                      <td className="mono">{m.mae.toFixed(4)}</td>
                      <td className="mono">{m.r2.toFixed(4)}</td>
                      <td className="mono">{m.nasa_score.toFixed(2)}</td>
                      <td className="mono">{m.early_pred_count} / {m.late_pred_count}</td>
                      <td className="mono">{m.train_time_sec.toFixed(2)}</td>
                      <td className="mono">{m.latency_ms.p99_ms.toFixed(3)}</td>
                    </tr>
                  )
                })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Track 2: UCI AI4I 2020 고장 분류 (8종 모델 비교)</h2>
            <p className="panel-sub">
              선정 기준: VAL PR-AUC 최대 · 테스트 {ai.test_rows}건 (고장 {ai.test_failure_count}건) · 비용 FN=100, FP=5
            </p>
          </div>
          <span className="badge badge-ok mono">선정: {ai.best_model}</span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>모델</th>
                <th>계열</th>
                <th>VAL PR-AUC</th>
                <th>TEST PR-AUC</th>
                <th>ROC-AUC</th>
                <th>Rec@1%FPR</th>
                <th>F1</th>
                <th>비용/1k</th>
                <th>p99(ms)</th>
              </tr>
            </thead>
            <tbody>
              {[...ai.models]
                .sort((a, b) => b.pr_auc - a.pr_auc)
                .map((m) => {
                  const win = m.model === ai.best_model
                  return (
                    <tr key={m.model} className={win ? 'row-winner' : ''}>
                      <td className="mono">
                        {m.model}
                        {win && <span className="badge badge-ok" style={{ marginLeft: 6 }}>선정</span>}
                      </td>
                      <td>{m.family}</td>
                      <td className="mono">{m.val_pr_auc.toFixed(5)}</td>
                      <td className="mono">{m.pr_auc.toFixed(5)}</td>
                      <td className="mono">{m.roc_auc.toFixed(5)}</td>
                      <td className="mono">{(m.recall_at_fpr_1pct * 100).toFixed(2)}%</td>
                      <td className="mono">{m.f1_at_val_threshold.toFixed(4)}</td>
                      <td className="mono">{m.expected_cost_per_1k.toFixed(1)}</td>
                      <td className="mono">{m.latency_ms.p99_ms.toFixed(3)}</td>
                    </tr>
                  )
                })}
            </tbody>
          </table>
        </div>
      </section>

      {servingRows.length > 0 && (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">ONNX Runtime 서빙 지연시간 비교 (batch=1)</h2>
              <p className="panel-sub">100Hz 제어 루프(10ms 예산) 안쪽에서 동작하는지 확인한 단건 추론 실측입니다.</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>트랙</th>
                  <th>모델</th>
                  <th>크기(KB)</th>
                  <th>Native p99(ms)</th>
                  <th>ONNX p99(ms)</th>
                  <th>가속 배수</th>
                  <th>최대 오차</th>
                </tr>
              </thead>
              <tbody>
                {servingRows.map((r) => (
                  <tr key={r.track}>
                    <td className="mono">{r.track}</td>
                    <td className="mono">{r.model_name}</td>
                    <td className="mono">{r.onnx_size_kb.toFixed(2)}</td>
                    <td className="mono">{r.single_row_native.p99_ms.toFixed(4)}</td>
                    <td className="mono">{r.single_row_onnx.p99_ms.toFixed(4)}</td>
                    <td><span className="badge badge-ok mono">{r.single_p99_speedup.toFixed(2)}x</span></td>
                    <td className="mono">{r.max_abs_diff_vs_native.toExponential(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <div className="two-col-grid">
        {cmExp && (
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">C-MAPSS SHAP 상위 8개 피처</h2>
                <p className="panel-sub">{cmExp.model_name} · 초기 5사이클 대비 변화량(*_delta_init) 비중이 높습니다.</p>
              </div>
              <span className={psiClass(cmExp.drift_audit.prediction_score_psi.status)}>
                점수 PSI {cmExp.drift_audit.prediction_score_psi.psi.toFixed(3)} ({cmExp.drift_audit.prediction_score_psi.status})
              </span>
            </div>
            <div className="panel-body hbar-list">
              {cmExp.global_top_10_shap.slice(0, 8).map((s) => (
                <div key={s.feature} className="hbar-row">
                  <span className="hbar-label mono">{s.feature}</span>
                  <div className="hbar-track">
                    <div className="hbar-fill" style={{ width: `${Math.max(2, (s.mean_abs_shap / cmMaxShap) * 100)}%` }} />
                  </div>
                  <span className="hbar-value mono">{s.mean_abs_shap.toFixed(3)}</span>
                </div>
              ))}
            </div>
          </section>
        )}

        {aiExp && (
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">AI4I 2020 SHAP 상위 8개 피처</h2>
                <p className="panel-sub">{aiExp.model_name} · 물리 유도 피처 3종이 상위 5위 안에 포함됐습니다.</p>
              </div>
              <span className={psiClass(aiExp.drift_audit.prediction_score_psi.status)}>
                점수 PSI {aiExp.drift_audit.prediction_score_psi.psi.toFixed(4)} ({aiExp.drift_audit.prediction_score_psi.status})
              </span>
            </div>
            <div className="panel-body hbar-list">
              {aiExp.global_top_10_shap.slice(0, 8).map((s) => (
                <div key={s.feature} className="hbar-row">
                  <span className="hbar-label mono">{s.feature}</span>
                  <div className="hbar-track">
                    <div className="hbar-fill ok" style={{ width: `${Math.max(2, (s.mean_abs_shap / aiMaxShap) * 100)}%` }} />
                  </div>
                  <span className="hbar-value mono">{s.mean_abs_shap.toFixed(3)}</span>
                </div>
              ))}
            </div>
          </section>
        )}
      </div>

      {data?.phase5_cmapss_multi && (() => {
        const mc = data.phase5_cmapss_multi!
        const abl = mc.fd002_regime_norm_ablation
        const uni = mc.unified_all
        return (
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Phase 5: C-MAPSS FD001~FD004 다중 운전조건 및 군집 정규화</h2>
                <p className="panel-sub">
                  K-Means(6) 운전조건별 정규화 Ablation · FD002 TEST RMSE {abl.raw_test_rmse.toFixed(2)} → {abl.norm_test_rmse.toFixed(2)} (개선 {abl.test_rmse_gain >= 0 ? `-${abl.test_rmse_gain.toFixed(2)}` : `+${Math.abs(abl.test_rmse_gain).toFixed(2)}`}) · 통합 모델 ONNX p99 {uni.onnx_serving.single_p99_ms.toFixed(3)}ms
                </p>
              </div>
              <span className="badge badge-ok mono">통합 선정: {uni.best_overall_model}</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>서브셋 / 실험</th>
                    <th>운전조건</th>
                    <th>테스트 엔진</th>
                    <th>개별 최고 모델</th>
                    <th>개별 TEST RMSE</th>
                    <th>개별 PHM08</th>
                    <th>통합 모델 TEST RMSE</th>
                    <th>통합 모델 PHM08</th>
                  </tr>
                </thead>
                <tbody>
                  {['FD001', 'FD002', 'FD003', 'FD004'].map((sub) => {
                    const s = mc.subsets[sub]
                    if (!s) return null
                    const best = s.models.find((m) => m.model === s.best_model) ?? s.models[0]
                    const u = uni.per_subset_breakdown[sub]
                    return (
                      <tr key={sub}>
                        <td className="mono">{sub}</td>
                        <td className="mono">{s.regimes}개 군집</td>
                        <td className="mono">{s.test_engines}대</td>
                        <td className="mono">{s.best_model}</td>
                        <td className="mono">{best.test_rmse.toFixed(4)}</td>
                        <td className="mono">{best.test_nasa_score.toFixed(1)}</td>
                        <td className="mono">{u ? u.test_rmse.toFixed(4) : '-'}</td>
                        <td className="mono">{u ? u.test_nasa_score.toFixed(1) : '-'}</td>
                      </tr>
                    )
                  })}
                  <tr className="row-winner">
                    <td className="mono">ALL (통합)</td>
                    <td className="mono">공통 21센서</td>
                    <td className="mono">{uni.test_engines}대</td>
                    <td className="mono">{uni.best_overall_model}</td>
                    <td className="mono" colSpan={2}>피처 {mc.feature_count_unified}개 · ONNX {uni.onnx_serving.onnx_size_kb.toFixed(0)}KB</td>
                    <td className="mono">{(uni.models.find((m) => m.model === uni.best_overall_model) ?? uni.models[0]).test_rmse.toFixed(4)}</td>
                    <td className="mono">{(uni.models.find((m) => m.model === uni.best_overall_model) ?? uni.models[0]).test_nasa_score.toFixed(1)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>
        )
      })()}
    </div>
  )
}
