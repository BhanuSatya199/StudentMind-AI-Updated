import React, { useCallback, useEffect, useState } from 'react';
import { Download, CheckCircle2, AlertCircle } from 'lucide-react';
import { api } from '../api.js';

export default function HumanEvaluation({ latestDiagnosis }) {
  const [tab, setTab] = useState('dashboard');
  const [bank, setBank] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [records, setRecords] = useState([]);
  const [cohortFilter, setCohortFilter] = useState('real');
  const [statusMsg, setStatusMsg] = useState(null);
  const [errMsg, setErrMsg] = useState(null);

  // Study workflow form state
  const [participantId, setParticipantId] = useState('P-001');
  const [consentGiven, setConsentGiven] = useState(false);
  const [isSynthetic, setIsSynthetic] = useState(false);
  const [selectedTopicId, setSelectedTopicId] = useState('dbms_normalization');
  const [useBank, setUseBank] = useState(true);
  const [preManualScore, setPreManualScore] = useState('40');
  const [preAnswers, setPreAnswers] = useState({});
  const [activeEval, setActiveEval] = useState(null);

  const [recsText, setRecsText] = useState('');
  const [intCompleted, setIntCompleted] = useState(true);
  const [intDuration, setIntDuration] = useState('30');
  const [intNotes, setIntNotes] = useState('');
  const [postManualScore, setPostManualScore] = useState('75');
  const [postAnswers, setPostAnswers] = useState({});

  const refreshStudyData = useCallback(async () => {
    try {
      const [aRes, rRes] = await Promise.all([
        api.getHumanEvalAnalytics(),
        api.getHumanEvalRecords('all'),
      ]);
      setAnalytics(aRes);
      setRecords(rRes.records || []);
    } catch (err) {
      setErrMsg(err.message || 'Unable to load evaluation records.');
    }
  }, []);

  useEffect(() => {
    api.getQuestionBank().then((res) => setBank(res.topics || [])).catch(() => {});
    refreshStudyData();
  }, [refreshStudyData]);

  useEffect(() => {
    if (latestDiagnosis?.diagnosis?.recommendations?.length && !recsText) {
      setRecsText(
        latestDiagnosis.diagnosis.recommendations.map((r) => `${r.category}: ${r.title}`).join('\n')
      );
    }
  }, [latestDiagnosis, recsText]);

  const activeTopic = bank.find((t) => t.topic_id === selectedTopicId) || bank[0] || null;
  const activeCohortStats =
    analytics && (cohortFilter === 'synthetic' ? analytics.synthetic_demo : analytics.real_study);

  const handlePreTestSubmit = async (e) => {
    e.preventDefault();
    setErrMsg(null);
    setStatusMsg(null);
    try {
      const created = await api.submitPreTest({
        participant_id: participantId.trim(),
        consent_given: consentGiven,
        subject: activeTopic ? activeTopic.subject : 'Computer Science',
        topic: activeTopic ? activeTopic.topic : selectedTopicId,
        topic_id: useBank && activeTopic ? activeTopic.topic_id : null,
        answers: useBank && activeTopic ? preAnswers : null,
        manual_score: useBank ? null : Number(preManualScore),
        is_synthetic: isSynthetic,
        recommendations_provided: recsText.split('\n').map((s) => s.trim()).filter(Boolean),
      });
      setActiveEval(created);
      setStatusMsg(`Pre-test saved for ${created.participant_id} (${created.pre_test_score}/100).`);
      await refreshStudyData();
    } catch (err) {
      setErrMsg(err.message);
    }
  };

  const handleInterventionSubmit = async (e) => {
    e.preventDefault();
    if (!activeEval) return;
    setErrMsg(null);
    setStatusMsg(null);
    try {
      const updated = await api.submitIntervention({
        evaluation_id: activeEval.id,
        recommendations_provided: recsText.split('\n').map((s) => s.trim()).filter(Boolean),
        intervention_completed: intCompleted,
        intervention_duration_minutes: Number(intDuration) || 0,
        intervention_notes: intNotes,
      });
      setActiveEval(updated);
      setStatusMsg(`Intervention saved for ${updated.participant_id}.`);
      await refreshStudyData();
    } catch (err) {
      setErrMsg(err.message);
    }
  };

  const handlePostTestSubmit = async (e) => {
    e.preventDefault();
    if (!activeEval) return;
    setErrMsg(null);
    setStatusMsg(null);
    try {
      const completed = await api.submitPostTest({
        evaluation_id: activeEval.id,
        answers: useBank && activeEval.topic_id ? postAnswers : null,
        manual_score: useBank && activeEval.topic_id ? null : Number(postManualScore),
      });
      setActiveEval(completed);
      setStatusMsg(
        `Post-test saved for ${completed.participant_id}: Pre ${completed.pre_test_score} → Post ${completed.post_test_score} (Gain: ${completed.learning_gain >= 0 ? '+' : ''}${completed.learning_gain}).`
      );
      await refreshStudyData();
    } catch (err) {
      setErrMsg(err.message);
    }
  };

  return (
    <div>
      <div className="soft-note">
        Real-student evaluation is planned as a next research step. Real participant entries and
        synthetic test entries are stored and analyzed separately.
      </div>

      <div className="examples-row" style={{ marginBottom: 14 }}>
        {[
          { id: 'dashboard', label: 'Summary' },
          { id: 'workflow', label: 'New Evaluation' },
          { id: 'records', label: `Records (${records.length})` },
        ].map((item) => (
          <button
            key={item.id}
            type="button"
            className={`example-btn ${tab === item.id ? 'active' : ''}`}
            onClick={() => setTab(item.id)}
          >
            {item.label}
          </button>
        ))}
      </div>

      {errMsg && (
        <div className="error-box">
          <AlertCircle size={15} />
          <span>{errMsg}</span>
        </div>
      )}
      {statusMsg && (
        <div className="ok-note">
          <CheckCircle2 size={14} style={{ verticalAlign: '-2px', marginRight: 6 }} />
          {statusMsg}
        </div>
      )}

      {tab === 'dashboard' && activeCohortStats && (
        <div>
          <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 12 }}>
            <div className="examples-row">
              <button
                type="button"
                className={`example-btn ${cohortFilter === 'real' ? 'active' : ''}`}
                onClick={() => setCohortFilter('real')}
              >
                Real Study ({analytics.real_study.participants_total})
              </button>
              <button
                type="button"
                className={`example-btn ${cohortFilter === 'synthetic' ? 'active' : ''}`}
                onClick={() => setCohortFilter('synthetic')}
              >
                Synthetic Tests ({analytics.synthetic_demo.participants_total})
              </button>
            </div>
            <div style={{ display: 'flex', gap: 6 }}>
              <a className="example-btn" href={api.humanEvalReportUrl('csv', cohortFilter)} style={{ textDecoration: 'none', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                <Download size={13} /> CSV
              </a>
              <a className="example-btn" href={api.humanEvalReportUrl('json', cohortFilter)} style={{ textDecoration: 'none', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                <Download size={13} /> JSON
              </a>
            </div>
          </div>

          <div className="kpi-grid">
            <div className="kpi-box">
              <div className="kpi-label">Participants</div>
              <div className="kpi-val">{activeCohortStats.participants_total}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Completed</div>
              <div className="kpi-val">{activeCohortStats.completed_evaluations}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Incomplete</div>
              <div className="kpi-val">{activeCohortStats.incomplete_evaluations}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Mean Gain</div>
              <div className="kpi-val">
                {activeCohortStats.learning_gain_distribution.mean !== null
                  ? `${activeCohortStats.learning_gain_distribution.mean >= 0 ? '+' : ''}${activeCohortStats.learning_gain_distribution.mean}`
                  : '—'}
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Hake&apos;s g</div>
              <div className="kpi-val">
                {activeCohortStats.mean_normalized_gain_hake !== null
                  ? activeCohortStats.mean_normalized_gain_hake.toFixed(3)
                  : '—'}
              </div>
            </div>
          </div>

          <div className="soft-note" style={{ marginBottom: 0 }}>
            <strong>Statistical Test:</strong>{' '}
            {activeCohortStats.statistical_tests.eligible ? (
              <span className="mono">
                t({activeCohortStats.statistical_tests.paired_t_test.df}) = {activeCohortStats.statistical_tests.paired_t_test.t_statistic}, p = {activeCohortStats.statistical_tests.paired_t_test.p_value}, Cohen&apos;s d_z = {activeCohortStats.statistical_tests.cohens_dz} ({activeCohortStats.statistical_tests.effect_size_interpretation})
              </span>
            ) : (
              activeCohortStats.statistical_tests.reason
            )}
          </div>
        </div>
      )}

      {tab === 'workflow' && (
        <div className="grid-2">
          <form className="result-subcard" onSubmit={handlePreTestSubmit}>
            <h3 className="subcard-title">1. Consent &amp; Pre-Test</h3>
            <div className="field">
              <label htmlFor="he_pid">Anonymized Participant ID</label>
              <input id="he_pid" value={participantId} onChange={(e) => setParticipantId(e.target.value)} required />
            </div>
            <div className="field">
              <label htmlFor="he_topic">Assessment Topic</label>
              <select id="he_topic" value={selectedTopicId} onChange={(e) => { setSelectedTopicId(e.target.value); setPreAnswers({}); setPostAnswers({}); }}>
                {bank.map((t) => (
                  <option key={t.topic_id} value={t.topic_id}>{t.subject} — {t.topic}</option>
                ))}
              </select>
            </div>
            <label style={{ display: 'flex', gap: 7, fontSize: '0.8rem', alignItems: 'center', marginBottom: 6 }}>
              <input type="checkbox" checked={consentGiven} onChange={(e) => setConsentGiven(e.target.checked)} />
              Informed consent obtained
            </label>
            <label style={{ display: 'flex', gap: 7, fontSize: '0.8rem', alignItems: 'center', marginBottom: 6 }}>
              <input type="checkbox" checked={isSynthetic} onChange={(e) => setIsSynthetic(e.target.checked)} />
              Mark as synthetic test entry
            </label>
            <label style={{ display: 'flex', gap: 7, fontSize: '0.8rem', alignItems: 'center', marginBottom: 10 }}>
              <input type="checkbox" checked={useBank} onChange={(e) => setUseBank(e.target.checked)} />
              Use verified 5-item question bank
            </label>

            {useBank && activeTopic ? (
              <div style={{ display: 'grid', gap: 8, marginBottom: 10 }}>
                {activeTopic.pre_test.map((q, idx) => (
                  <div className="field" style={{ marginBottom: 0 }} key={q.id}>
                    <label style={{ fontWeight: 500 }}>{idx + 1}. {q.prompt}</label>
                    <select
                      aria-label={`Pre-test question ${idx + 1}`}
                      value={preAnswers[q.id] ?? ''}
                      onChange={(e) => setPreAnswers((prev) => ({ ...prev, [q.id]: Number(e.target.value) }))}
                      required
                    >
                      <option value="" disabled>Select answer</option>
                      {q.options.map((opt, oi) => (
                        <option key={oi} value={oi}>{opt}</option>
                      ))}
                    </select>
                  </div>
                ))}
              </div>
            ) : (
              <div className="field">
                <label htmlFor="he_pre_manual">Pre-Test Score (0–100)</label>
                <input id="he_pre_manual" type="number" min="0" max="100" value={preManualScore} onChange={(e) => setPreManualScore(e.target.value)} />
              </div>
            )}

            <button type="submit" className="btn-primary" style={{ width: '100%' }}>Save Pre-Test</button>
          </form>

          <div>
            <form className="result-subcard" onSubmit={handleInterventionSubmit}>
              <h3 className="subcard-title">
                2. Intervention {activeEval ? `(#${activeEval.id})` : ''}
              </h3>
              <div className="field">
                <label htmlFor="he_recs">Recommendations Provided</label>
                <textarea id="he_recs" rows={3} value={recsText} onChange={(e) => setRecsText(e.target.value)} placeholder="One recommendation per line" />
              </div>
              <div className="grid-2">
                <div className="field">
                  <label htmlFor="he_dur">Duration (min)</label>
                  <input id="he_dur" type="number" min="0" value={intDuration} onChange={(e) => setIntDuration(e.target.value)} />
                </div>
                <label style={{ display: 'flex', gap: 6, alignItems: 'center', fontSize: '0.8rem', marginTop: 14 }}>
                  <input type="checkbox" checked={intCompleted} onChange={(e) => setIntCompleted(e.target.checked)} />
                  Completed
                </label>
              </div>
              <div className="field">
                <label htmlFor="he_notes">Notes</label>
                <input id="he_notes" value={intNotes} onChange={(e) => setIntNotes(e.target.value)} />
              </div>
              <button type="submit" className="btn-primary" style={{ width: '100%' }} disabled={!activeEval}>Save Intervention</button>
            </form>

            <form className="result-subcard" onSubmit={handlePostTestSubmit}>
              <h3 className="subcard-title">3. Post-Test</h3>
              {useBank && activeTopic && activeEval?.topic_id ? (
                <div style={{ display: 'grid', gap: 8, marginBottom: 10 }}>
                  {activeTopic.post_test.map((q, idx) => (
                    <div className="field" style={{ marginBottom: 0 }} key={q.id}>
                      <label style={{ fontWeight: 500 }}>{idx + 1}. {q.prompt}</label>
                      <select
                        aria-label={`Post-test question ${idx + 1}`}
                        value={postAnswers[q.id] ?? ''}
                        onChange={(e) => setPostAnswers((prev) => ({ ...prev, [q.id]: Number(e.target.value) }))}
                        required
                      >
                        <option value="" disabled>Select answer</option>
                        {q.options.map((opt, oi) => (
                          <option key={oi} value={oi}>{opt}</option>
                        ))}
                      </select>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="field">
                  <label htmlFor="he_post_manual">Post-Test Score (0–100)</label>
                  <input id="he_post_manual" type="number" min="0" max="100" value={postManualScore} onChange={(e) => setPostManualScore(e.target.value)} />
                </div>
              )}
              <button type="submit" className="btn-primary" style={{ width: '100%' }} disabled={!activeEval}>Save Post-Test</button>
            </form>
          </div>
        </div>
      )}

      {tab === 'records' && (
        <div className="table-wrap" style={{ marginBottom: 0 }}>
          <table className="clean-table">
            <thead>
              <tr>
                <th>Participant</th>
                <th>Cohort</th>
                <th>Topic</th>
                <th>Pre</th>
                <th>Post</th>
                <th>Gain</th>
                <th>Status</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {records.length === 0 ? (
                <tr><td colSpan={8} style={{ textAlign: 'center', color: '#7c8ca3' }}>No evaluation records saved yet.</td></tr>
              ) : (
                records.map((r) => (
                  <tr key={r.id}>
                    <td className="mono">{r.participant_id}</td>
                    <td><span className={`mini-pill ${r.is_synthetic ? 'med' : 'low'}`}>{r.is_synthetic ? 'Synthetic' : 'Real'}</span></td>
                    <td>{r.topic}</td>
                    <td className="mono">{r.pre_test_score}</td>
                    <td className="mono">{r.post_test_score ?? '—'}</td>
                    <td className="mono">{r.learning_gain !== null ? `${r.learning_gain >= 0 ? '+' : ''}${r.learning_gain}` : '—'}</td>
                    <td>{r.status}</td>
                    <td>
                      {r.status !== 'completed' && (
                        <button type="button" className="example-btn" style={{ padding: '3px 8px', fontSize: '0.74rem' }} onClick={() => { setActiveEval(r); setTab('workflow'); }}>
                          Resume
                        </button>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
