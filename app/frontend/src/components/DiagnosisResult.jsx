import React from 'react';
import { CheckCircle2, ArrowRight, Loader2 } from 'lucide-react';

function levelKey(category) {
  const c = String(category || 'Low').toLowerCase();
  if (c.includes('high')) return 'high';
  if (c.includes('med')) return 'medium';
  return 'low';
}

const LEVEL_MESSAGES = {
  low: 'Learning progress looks good.',
  medium: 'Some learning areas may need attention.',
  high: 'Additional learning support is recommended.',
};

export default function DiagnosisResult({ result, loading }) {
  if (loading && !result) {
    return (
      <section className="panel" aria-live="polite">
        <div className="quiet-prompt">
          <Loader2 size={20} className="spin" style={{ verticalAlign: '-4px', marginRight: 8 }} />
          Analyzing student assessment data...
        </div>
      </section>
    );
  }

  if (!result) {
    return (
      <section className="panel" aria-live="polite">
        <h2 className="panel-heading">Student Learning Analysis</h2>
        <div className="quiet-prompt">
          Select a quick test example or enter student details above, then click{' '}
          <strong>Analyze Student</strong> to view learning support results.
        </div>
      </section>
    );
  }

  const ml = result.ml_prediction;
  const diag = result.diagnosis;
  const key = levelKey(ml.predicted_risk_category);
  const confidencePct = (Number(ml.prediction_confidence || 0) * 100).toFixed(1);
  const categories = diag.problem_categories || [];
  const weakTopics = diag.weak_topics || [];
  const recommendations = diag.recommendations || [];

  return (
    <section className="panel" aria-live="polite" aria-label="Student Learning Analysis">
      <h2 className="panel-heading">Student Learning Analysis</h2>

      {/* A. Learning Support Level + B. Prediction Confidence */}
      <div className="result-summary-grid">
        <div className={`support-card ${key}`}>
          <div className="card-kicker">Learning Support Level</div>
          <h3 className={`support-level ${key}`}>{ml.predicted_risk_category}</h3>
          <p className="support-desc">{LEVEL_MESSAGES[key]}</p>
        </div>

        <div className="confidence-card">
          <div className="card-kicker">Prediction Confidence</div>
          <div className="confidence-value mono">{confidencePct}%</div>
          <div className="progress-track">
            <div className={`progress-fill ${key}`} style={{ width: `${Math.min(100, Number(confidencePct))}%` }} />
          </div>
        </div>
      </div>

      {/* C. Main Learning Areas */}
      <div className="result-subcard">
        <h3 className="subcard-title">Main Learning Areas</h3>
        {categories.length > 0 ? (
          <div className="tag-list">
            {categories.map((cat) => (
              <span className="area-tag" key={cat}>
                {cat}
              </span>
            ))}
          </div>
        ) : (
          <div className="tag-list">
            <span className="area-tag good">
              <CheckCircle2 size={14} style={{ marginRight: 5 }} />
              No major learning difficulties identified
            </span>
          </div>
        )}
        {weakTopics.length > 0 && (
          <p className="weak-topic-note">
            <strong>Topics needing focus:</strong>{' '}
            {weakTopics.map((t) => `${t.topic_name} (${t.accuracy_pct}%)`).join(', ')}
          </p>
        )}
      </div>

      {/* D. Personalized Recommendations */}
      <div className="result-subcard">
        <h3 className="subcard-title">Personalized Recommendations</h3>
        <ul className="rec-list">
          {recommendations.map((rec, idx) => (
            <li className="rec-row" key={idx}>
              <ArrowRight size={15} className="rec-row-icon" />
              <div>
                <div className="rec-row-title">{rec.title}</div>
                <div className="rec-row-action">{rec.action}</div>
              </div>
            </li>
          ))}
        </ul>
      </div>

      {/* E. Analysis Information */}
      <div className="info-cards">
        <div className="info-card">
          <div className="info-card-label">Model Name</div>
          <div className="info-card-val">{ml.model_name}</div>
        </div>
        <div className="info-card">
          <div className="info-card-label">Processing Time</div>
          <div className="info-card-val mono">{ml.inference_latency_ms} ms</div>
        </div>
        <div className="info-card">
          <div className="info-card-label">Model Version</div>
          <div className="info-card-val mono">v{ml.model_version}</div>
        </div>
      </div>
    </section>
  );
}
