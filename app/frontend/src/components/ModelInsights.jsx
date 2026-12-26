import React, { useState } from 'react';
import { ChevronDown, ChevronUp } from 'lucide-react';
import { api } from '../api.js';
import HumanEvaluation from './HumanEvaluation.jsx';

export default function ModelInsights({ metrics, modelInfo, researchAudit, latestResult }) {
  const [expanded, setExpanded] = useState(false);
  const [tab, setTab] = useState('performance');

  const best = metrics?.best_model_test_metrics || {};
  const compared = metrics?.models_compared || [];
  const cm = best.confusion_matrix || [];
  const labels = best.class_labels || ['Low', 'Medium', 'High'];
  const featImp = (metrics?.feature_importance || []).slice(0, 8);
  const maxImp = Math.max(...featImp.map((f) => f.importance), 0.0001);

  const localShap = latestResult?.ml_prediction?.explainability?.top_contributors || [];
  const maxShap = Math.max(...localShap.map((i) => i.abs_impact), 0.001);
  const trace = latestResult?.pipeline_trace || [];
  const featuresUsed = latestResult?.ml_prediction?.feature_transparency?.features_used || null;

  return (
    <section className="details-shell" aria-label="Model Details">
      <button
        type="button"
        className="details-toggle"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
      >
        <span>Model Details</span>
        {expanded ? <ChevronUp size={17} /> : <ChevronDown size={17} />}
      </button>

      {expanded && (
        <div className="panel details-content">
          <div className="tab-bar" role="tablist">
            {[
              { id: 'performance', label: 'Model Performance' },
              { id: 'explanation', label: 'SHAP Explanation' },
              { id: 'research', label: 'Dataset & Research' },
              { id: 'human_eval', label: 'Human Evaluation' },
            ].map((item) => (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={tab === item.id}
                className={`tab-btn ${tab === item.id ? 'active' : ''}`}
                onClick={() => setTab(item.id)}
              >
                {item.label}
              </button>
            ))}
          </div>

          {/* Tab 1: Model Performance & Comparison */}
          {tab === 'performance' && metrics && (
            <div>
              <div className="kpi-grid">
                <div className="kpi-box">
                  <div className="kpi-label">Accuracy</div>
                  <div className="kpi-val">{(best.accuracy * 100).toFixed(2)}%</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Macro Precision</div>
                  <div className="kpi-val">{(best.precision_macro * 100).toFixed(2)}%</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Macro Recall</div>
                  <div className="kpi-val">{(best.recall_macro * 100).toFixed(2)}%</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Macro F1</div>
                  <div className="kpi-val">{(best.f1_macro * 100).toFixed(2)}%</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">ROC-AUC (OvR)</div>
                  <div className="kpi-val">{best.roc_auc_ovr_macro?.toFixed(4) ?? 'N/A'}</div>
                </div>
              </div>

              <h3 className="subcard-title">Model Comparison (5-Fold Group CV &amp; Holdout Test)</h3>
              <div className="table-wrap">
                <table className="clean-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>CV Macro F1</th>
                      <th>Accuracy</th>
                      <th>Macro F1</th>
                      <th>Weighted F1</th>
                      <th>ROC-AUC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {compared.map((m) => (
                      <tr key={m.slug} className={m.selected ? 'row-highlight' : ''}>
                        <td>{m.display_name}{m.selected ? ' (Selected)' : ''}</td>
                        <td className="mono">{(m.cv_f1_macro_mean * 100).toFixed(2)}% ± {(m.cv_f1_macro_std * 100).toFixed(2)}%</td>
                        <td className="mono">{(m.test_accuracy * 100).toFixed(2)}%</td>
                        <td className="mono">{(m.test_f1_macro * 100).toFixed(2)}%</td>
                        <td className="mono">{(m.test_f1_weighted * 100).toFixed(2)}%</td>
                        <td className="mono">{m.test_roc_auc_ovr_macro?.toFixed(4) ?? 'N/A'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {researchAudit?.ablation_study && (
                <>
                  <h3 className="subcard-title">Ablation Study (Coursework vs. Coursework + Engagement)</h3>
                  <div className="table-wrap">
                    <table className="clean-table">
                      <thead>
                        <tr>
                          <th>Configuration</th>
                          <th>Accuracy</th>
                          <th>Macro F1</th>
                          <th>ROC-AUC</th>
                          <th>Log Loss</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr>
                          <td>Coursework only ({researchAudit.ablation_study.coursework_only_features} features)</td>
                          <td className="mono">{(researchAudit.ablation_study.coursework_only.accuracy * 100).toFixed(2)}%</td>
                          <td className="mono">{(researchAudit.ablation_study.coursework_only.f1_macro * 100).toFixed(2)}%</td>
                          <td className="mono">{researchAudit.ablation_study.coursework_only.roc_auc_ovr_macro.toFixed(4)}</td>
                          <td className="mono">{researchAudit.ablation_study.coursework_only.log_loss.toFixed(4)}</td>
                        </tr>
                        <tr className="row-highlight">
                          <td>Coursework + VLE ({researchAudit.ablation_study.coursework_plus_vle_features} features)</td>
                          <td className="mono">{(researchAudit.ablation_study.coursework_plus_vle.accuracy * 100).toFixed(2)}%</td>
                          <td className="mono">{(researchAudit.ablation_study.coursework_plus_vle.f1_macro * 100).toFixed(2)}%</td>
                          <td className="mono">{researchAudit.ablation_study.coursework_plus_vle.roc_auc_ovr_macro.toFixed(4)}</td>
                          <td className="mono">{researchAudit.ablation_study.coursework_plus_vle.log_loss.toFixed(4)}</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </>
              )}

              <div className="grid-2" style={{ marginBottom: 16 }}>
                <div>
                  <h3 className="subcard-title">Confusion Matrix ({metrics.selected_model_name})</h3>
                  <div className="table-wrap" style={{ marginBottom: 0 }}>
                    <table className="clean-table">
                      <thead>
                        <tr>
                          <th>Actual \ Pred</th>
                          {labels.map((l) => <th key={l}>{l}</th>)}
                        </tr>
                      </thead>
                      <tbody>
                        {cm.map((row, rIdx) => (
                          <tr key={labels[rIdx]}>
                            <th>{labels[rIdx]}</th>
                            {row.map((cell, cIdx) => (
                              <td key={cIdx} className="mono" style={{ fontWeight: rIdx === cIdx ? 700 : 400 }}>
                                {Number(cell).toLocaleString()}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div>
                  <h3 className="subcard-title">Top Feature Importance</h3>
                  {featImp.map((item) => (
                    <div className="simple-bar-row" style={{ gridTemplateColumns: 'minmax(130px, 1.4fr) 1fr 48px' }} key={item.feature}>
                      <span className="mono" style={{ fontSize: '0.73rem', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{item.feature}</span>
                      <div className="progress-track">
                        <div className="progress-fill" style={{ width: `${(item.importance / maxImp) * 100}%` }} />
                      </div>
                      <span className="mono" style={{ fontSize: '0.73rem', textAlign: 'right' }}>{item.normalized_pct.toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="fig-grid">
                <div className="fig-box">
                  <h4>Model Comparison</h4>
                  <img src={api.figureUrl('model_comparison.png')} alt="Model Comparison Chart" loading="lazy" />
                </div>
                <div className="fig-box">
                  <h4>Confusion Matrix</h4>
                  <img src={api.figureUrl('confusion_matrix.png')} alt="Confusion Matrix Chart" loading="lazy" />
                </div>
                <div className="fig-box">
                  <h4>Feature Importance</h4>
                  <img src={api.figureUrl('feature_importance.png')} alt="Feature Importance Chart" loading="lazy" />
                </div>
                <div className="fig-box">
                  <h4>Global SHAP Summary</h4>
                  <img src={api.figureUrl('shap_summary.png')} alt="Global SHAP Summary" loading="lazy" />
                </div>
              </div>
            </div>
          )}

          {/* Tab 2: SHAP Explanation & Pipeline Trace */}
          {tab === 'explanation' && (
            <div>
              <h3 className="subcard-title">Latest Prediction SHAP Attribution</h3>
              {localShap.length > 0 ? (
                <div style={{ marginBottom: 16 }}>
                  {localShap.slice(0, 8).map((item) => {
                    const pct = (item.abs_impact / maxShap) * 100;
                    const pos = item.shap_value >= 0;
                    return (
                      <div className="shap-line" key={item.feature}>
                        <span className="mono" style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {item.feature}
                        </span>
                        <div className="shap-track">
                          <div className="shap-left">{!pos && <div className="shap-neg" style={{ width: `${pct}%` }} />}</div>
                          <div className="shap-right">{pos && <div className="shap-pos" style={{ width: `${pct}%` }} />}</div>
                        </div>
                        <span className="mono" style={{ textAlign: 'right', color: pos ? '#991b1b' : '#1d4ed8' }}>
                          {pos ? '+' : ''}{item.shap_value.toFixed(3)}
                        </span>
                      </div>
                    );
                  })}
                  <div className="soft-note" style={{ marginTop: 8 }}>
                    Red bars push toward the predicted class ({latestResult.ml_prediction.predicted_risk_category}); blue bars push away.
                  </div>
                </div>
              ) : (
                <div className="soft-note">
                  Analyze a student above to inspect the live SHAP explanation for that prediction.
                </div>
              )}

              {trace.length > 0 && (
                <>
                  <h3 className="subcard-title">Execution Pipeline Trace</h3>
                  <div style={{ marginBottom: 16 }}>
                    {trace.map((step) => (
                      <div className="trace-row" key={step.stage}>
                        <strong>{step.stage}</strong>
                        <span className="mono" style={{ color: '#2563eb' }}>{step.component}</span>
                        <span style={{ color: '#5b6b82', flex: 1 }}>{step.detail}</span>
                        {step.latency_ms !== undefined && <span className="mono">{step.latency_ms} ms</span>}
                      </div>
                    ))}
                  </div>
                </>
              )}

              {featuresUsed && (
                <>
                  <h3 className="subcard-title">Features Passed to ML Model</h3>
                  <div className="table-wrap">
                    <table className="clean-table">
                      <thead>
                        <tr><th>Feature</th><th>Value</th></tr>
                      </thead>
                      <tbody>
                        {Object.entries(featuresUsed).map(([k, v]) => (
                          <tr key={k}>
                            <td className="mono">{k}</td>
                            <td className="mono">{v === null || v === undefined ? 'Imputed' : String(v)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          )}

          {/* Tab 3: Dataset & Research Evaluation Details */}
          {tab === 'research' && (
            <div>
              {modelInfo?.dataset && (
                <div className="soft-note">
                  <strong>Dataset:</strong> {modelInfo.dataset.name} (DOI: {modelInfo.dataset.doi}) ·{' '}
                  {modelInfo.dataset.total_enrollments?.toLocaleString()} enrollments across{' '}
                  {modelInfo.dataset.unique_students?.toLocaleString()} unique students · Split student overlap:{' '}
                  <strong>{modelInfo.dataset.student_overlap}</strong>.
                </div>
              )}

              {researchAudit && (
                <>
                  <h3 className="subcard-title">Evidence Source Separation</h3>
                  <div className="soft-note">
                    Course-level learning support predictions come from the OULAD-trained XGBoost model.
                    Topic-level learning areas (Topic Weakness, Repeated Mistakes, Inconsistent Practice,
                    Revision Requirement) are evaluated directly from the student responses entered in the form,
                    since OULAD does not contain question-level correctness logs.
                  </div>

                  <h3 className="subcard-title">Diagnosis &amp; Recommendation Audit (Synthetic Verification)</h3>
                  <div className="table-wrap">
                    <table className="clean-table">
                      <tbody>
                        <tr><td>Diagnosis Coverage</td><td className="mono">{(researchAudit.recommendation_evaluation.diagnosis_coverage_rate * 100).toFixed(1)}%</td></tr>
                        <tr><td>Evidence Traceability (Findings)</td><td className="mono">{(researchAudit.recommendation_evaluation.findings_evidence_traceability_rate * 100).toFixed(1)}%</td></tr>
                        <tr><td>Evidence Traceability (Recommendations)</td><td className="mono">{(researchAudit.recommendation_evaluation.recommendations_evidence_traceability_rate * 100).toFixed(1)}%</td></tr>
                        <tr><td>Deterministic Consistency</td><td className="mono">{(researchAudit.recommendation_evaluation.recommendation_consistency_rate * 100).toFixed(1)}%</td></tr>
                        <tr><td>Topic Relevance</td><td className="mono">{(researchAudit.recommendation_evaluation.topic_relevance_rate * 100).toFixed(1)}%</td></tr>
                        <tr><td>LLM Quiz Validation</td><td><span className="mini-pill low">Not Applicable (No LLM Used)</span></td></tr>
                      </tbody>
                    </table>
                  </div>

                  <div className="soft-note" style={{ marginBottom: 0 }}>
                    <strong>Research Evaluation Note:</strong> Real-student evaluation is planned as a next
                    research step. The built-in Pre-test → Intervention → Post-test workflow is available in
                    the <em>Human Evaluation</em> tab.
                  </div>
                </>
              )}
            </div>
          )}

          {/* Tab 4: Human Evaluation Module (preserved completely inside Model Details) */}
          {tab === 'human_eval' && (
            <HumanEvaluation latestDiagnosis={latestResult} embedded />
          )}
        </div>
      )}
    </section>
  );
}
