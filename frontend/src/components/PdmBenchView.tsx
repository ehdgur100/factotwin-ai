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

      {data?.phase7_cmapss_kfold && (() => {
        const kf = data.phase7_cmapss_kfold!
        const keys = ['FD001', 'FD002', 'FD003', 'FD004'].filter((k) => kf.subsets?.[k])
        const uni = kf.unified_all
        const uniBest = uni ? uni.models.find((m) => m.model === uni.best_overall_model) ?? uni.models[0] : null
        return (
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Phase 7: C-MAPSS 5-Fold GroupKFold(unit_id) OOF 검증</h2>
                <p className="panel-sub">
                  엔진 단위 누수 분리 교차검증 및 정규화 TCN+Attention 결합(dropout 0.20, weight_decay 0.002)
                  {uni?.onnx_serving ? ` · 통합 ONNX p99 ${uni.onnx_serving.single_p99_ms.toFixed(3)}ms` : ''}
                </p>
              </div>
              <span className="badge badge-info mono">5-Fold GroupKFold</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>서브셋</th>
                    <th>엔진(학습/테스트)</th>
                    <th>선정 모델</th>
                    <th>OOF RMSE</th>
                    <th>TEST RMSE</th>
                    <th>MAE</th>
                    <th>R2</th>
                    <th>PHM08 점수</th>
                  </tr>
                </thead>
                <tbody>
                  {keys.map((k) => {
                    const s = kf.subsets[k]
                    const best = s.models.find((m) => m.model === s.best_model) ?? s.models[0]
                    return (
                      <tr key={k}>
                        <td className="mono">{k}</td>
                        <td className="mono">{s.train_engines} / {s.test_engines}대</td>
                        <td className="mono">{s.best_model}</td>
                        <td className="mono">{best.oof_rmse.toFixed(4)}</td>
                        <td className="mono">{best.test_rmse.toFixed(4)}</td>
                        <td className="mono">{best.test_mae.toFixed(4)}</td>
                        <td className="mono">{best.test_r2.toFixed(4)}</td>
                        <td className="mono">{best.test_nasa_score.toFixed(2)}</td>
                      </tr>
                    )
                  })}
                  {uni && uniBest && (
                    <tr className="row-winner">
                      <td className="mono">ALL (통합)</td>
                      <td className="mono">{uni.train_rows.toLocaleString('ko-KR')}행 / {uni.test_engines}대</td>
                      <td className="mono">{uni.best_overall_model}</td>
                      <td className="mono">{uniBest.oof_rmse.toFixed(4)}</td>
                      <td className="mono">{uniBest.test_rmse.toFixed(4)}</td>
                      <td className="mono">{uniBest.test_mae.toFixed(4)}</td>
                      <td className="mono">{uniBest.test_r2.toFixed(4)}</td>
                      <td className="mono">{uniBest.test_nasa_score.toFixed(2)}</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </section>
        )
      })()}

      {data?.phase7_scania_aps && (() => {
        const sc = data.phase7_scania_aps!
        const maxS = sc.global_top_10_shap[0]?.mean_abs_shap ?? 1
        return (
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Phase 7: UCI 421 Scania APS 실측 대형 트럭 고장 예측</h2>
                <p className="panel-sub">
                  학습 {sc.dataset.train_rows.toLocaleString('ko-KR')}대(고장 {sc.dataset.train_pos_pct}%) vs 테스트 {sc.dataset.test_rows.toLocaleString('ko-KR')}대(고장 {sc.dataset.test_pos_pct}%) · 결측 {sc.dataset.missing_summary.train_overall_missing_pct}% · 비용 10×FP + 500×FN · ONNX p99 {sc.onnx_serving.single_p99_ms.toFixed(3)}ms
                </p>
              </div>
              <span className="badge badge-ok mono">선정: {sc.best_overall_model}</span>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>모델</th>
                    <th>보정</th>
                    <th>OOF PR-AUC</th>
                    <th>TEST PR-AUC</th>
                    <th>ROC-AUC</th>
                    <th>Brier (원본→보정)</th>
                    <th>Scania 비용</th>
                    <th>Bayes 임계 비용</th>
                    <th>FN / FP</th>
                  </tr>
                </thead>
                <tbody>
                  {sc.models.map((m) => {
                    const win = m.model === sc.best_overall_model
                    const cmx = m.calibrated_test.confusion_matrix
                    return (
                      <tr key={m.model} className={win ? 'row-winner' : ''}>
                        <td className="mono">{m.model}</td>
                        <td><span className="badge badge-info mono">{m.calibrator_method}</span></td>
                        <td className="mono">{m.oof_pr_auc.toFixed(5)}</td>
                        <td className="mono">{m.calibrated_test.pr_auc.toFixed(5)}</td>
                        <td className="mono">{m.calibrated_test.roc_auc.toFixed(5)}</td>
                        <td className="mono">{m.raw_test.brier.toFixed(5)} → {m.calibrated_test.brier.toFixed(5)}</td>
                        <td className="mono">{m.calibrated_test.scania_cost.toLocaleString('ko-KR')}</td>
                        <td className="mono">{m.calibrated_test.bayes_thr_cost.toLocaleString('ko-KR')}</td>
                        <td className="mono">{cmx.fn} / {cmx.fp}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
            {sc.global_top_10_shap.length > 0 && (
              <div className="panel-body hbar-list" style={{ borderTop: '1px solid var(--border-hairline)' }}>
                <div className="kv-label">Scania 전역 TreeSHAP 상위 8개 센서</div>
                {sc.global_top_10_shap.slice(0, 8).map((s) => (
                  <div key={s.feature} className="hbar-row">
                    <span className="hbar-label mono">{s.feature}</span>
                    <div className="hbar-track">
                      <div className="hbar-fill" style={{ width: `${Math.max(2, (s.mean_abs_shap / maxS) * 100)}%` }} />
                    </div>
                    <span className="hbar-value mono">{s.mean_abs_shap.toFixed(4)}</span>
                  </div>
                ))}
              </div>
            )}
          </section>
        )
      })()}

      {data?.phase7_metropt3 && (() => {
        const mp = data.phase7_metropt3!
        return (
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">Phase 7: UCI 791 MetroPT-3 실측 압축공기장치(151만 시점)</h2>
                <p className="panel-sub">
                  원시 {mp.dataset.raw_rows.toLocaleString('ko-KR')}행 → 5분 창 {mp.dataset.window_rows_5min.toLocaleString('ko-KR')}행 · 공식 공기 누출 4건(F1~F4) · ONNX p99 {mp.onnx_serving.single_p99_ms.toFixed(3)}ms
                </p>
              </div>
              <span className="badge badge-ok mono">지도 선정: {mp.task2_supervised_early_warning.selected_gbdt_model}</span>
            </div>
            <div className="two-col-grid" style={{ padding: 14 }}>
              <div>
                <div className="kv-label" style={{ marginBottom: 6 }}>과제 1: 비지도 정상 학습 (F1~F4, point adjustment 미사용)</div>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>모델</th>
                      <th>탐지 사건</th>
                      <th>평균 선행(분)</th>
                      <th>PR-AUC</th>
                      <th>오탐 구간/일</th>
                    </tr>
                  </thead>
                  <tbody>
                    {mp.task1_unsupervised_normal_only.models.map((m) => (
                      <tr key={m.model}>
                        <td className="mono">{m.model}</td>
                        <td className="mono">{m.events_caught} / {m.events_total}</td>
                        <td className="mono">{m.mean_lead_min_on_caught !== null ? m.mean_lead_min_on_caught.toFixed(1) : '-'}</td>
                        <td className="mono">{m.pr_auc_nopa.toFixed(4)}</td>
                        <td className="mono">{m.false_alarm_segments_per_day.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div>
                <div className="kv-label" style={{ marginBottom: 6 }}>계절성 드리프트 PSI 상위 센서 (2월 겨울 vs 7~8월 여름)</div>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>센서</th>
                      <th>PSI (2월 vs 여름)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {mp.seasonal_drift_psi.slice(0, 5).map((p) => (
                      <tr key={p.sensor}>
                        <td className="mono">{p.sensor}</td>
                        <td className="mono">{p.psi_feb_vs_summer.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
            <div className="table-wrap" style={{ borderTop: '1px solid var(--border-hairline)' }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>과제 2: 지도학습 조기경보 (Oil 온도 레벨 제외)</th>
                    <th>VAL PR-AUC</th>
                    <th>F4 탐지</th>
                    <th>TEST F4 PR-AUC</th>
                    <th>TEST ROC-AUC</th>
                    <th>오탐 구간/일</th>
                    <th>Oil 포함 시 TEST PR-AUC</th>
                  </tr>
                </thead>
                <tbody>
                  {mp.task2_supervised_early_warning.without_oil_temp_level.map((m) => {
                    const ab = mp.task2_supervised_early_warning.with_oil_temp_level_ablation.find((x) => x.model === m.model)
                    return (
                      <tr key={m.model} className={m.model === mp.task2_supervised_early_warning.selected_gbdt_model ? 'row-winner' : ''}>
                        <td className="mono">{m.model}</td>
                        <td className="mono">{m.val_pr_auc.toFixed(4)}</td>
                        <td className="mono">{m.test_f4.events_caught} / {m.test_f4.events_total}</td>
                        <td className="mono">{m.test_f4.pr_auc_nopa.toFixed(4)}</td>
                        <td className="mono">{m.test_f4.roc_auc_nopa.toFixed(4)}</td>
                        <td className="mono">{m.test_f4.false_alarm_segments_per_day.toFixed(3)}</td>
                        <td className="mono">{ab ? ab.test_f4.pr_auc_nopa.toFixed(4) : '-'}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </section>
        )
      })()}
    </div>
  )
}
