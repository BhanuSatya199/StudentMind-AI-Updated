import React, { useCallback, useEffect, useState } from 'react';
import { AlertCircle } from 'lucide-react';
import { api } from './api.js';
import Header from './components/Header.jsx';
import AssessmentForm from './components/AssessmentForm.jsx';
import DiagnosisResult from './components/DiagnosisResult.jsx';
import ModelInsights from './components/ModelInsights.jsx';
import { FALLBACK_PRESETS } from './data/presets.js';

const EMPTY_FORM = {
  student_id: '',
  course: 'BBB',
  subject: '',
  assignment_scores: '',
  quiz_scores: '',
  avg_assessment_score: '',
  number_of_attempts: '1',
  correct_answers: '0',
  incorrect_answers: '0',
  practice_frequency: '3',
  previous_assessment_performance: '',
  late_submission_rate: '0',
  previous_course_attempts: '0',
  topic_records: [],
};

function payloadToForm(payload) {
  return {
    student_id: payload.student_id || '',
    course: payload.course || 'BBB',
    subject: payload.subject || 'Database Management Systems',
    assignment_scores: (payload.assignment_scores || []).join(', '),
    quiz_scores: (payload.quiz_scores || []).join(', '),
    avg_assessment_score:
      payload.avg_assessment_score !== undefined && payload.avg_assessment_score !== null
        ? String(payload.avg_assessment_score)
        : '',
    number_of_attempts: String(payload.number_of_attempts ?? 1),
    correct_answers: String(payload.correct_answers ?? 0),
    incorrect_answers: String(payload.incorrect_answers ?? 0),
    practice_frequency: String(payload.practice_frequency ?? 3),
    previous_assessment_performance:
      payload.previous_assessment_performance !== undefined &&
      payload.previous_assessment_performance !== null
        ? String(payload.previous_assessment_performance)
        : '',
    late_submission_rate: String(payload.late_submission_rate ?? 0),
    previous_course_attempts: String(payload.previous_course_attempts ?? 0),
    topic_records: (payload.topic_records || []).map((t) => ({
      topic_name: t.topic_name || '',
      questions_attempted: t.questions_attempted ?? 10,
      correct_answers: t.correct_answers ?? 0,
      incorrect_answers: t.incorrect_answers ?? 0,
    })),
  };
}

function parseScoreList(raw) {
  if (!raw || !raw.trim()) return [];
  const parsed = raw
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
    .map((p) => Number(p));
  if (parsed.some((n) => Number.isNaN(n) || n < 0 || n > 100)) {
    throw new Error('All assignment and quiz scores must be numbers between 0 and 100.');
  }
  return parsed;
}

function formToPayload(form) {
  if (!form.student_id.trim()) throw new Error('Please enter a Student ID.');
  if (!form.subject.trim()) throw new Error('Please enter a Subject.');

  const assignment_scores = parseScoreList(form.assignment_scores);
  const quiz_scores = parseScoreList(form.quiz_scores);
  const avgRaw = form.avg_assessment_score.trim();
  const avg_assessment_score = avgRaw !== '' ? Number(avgRaw) : null;

  if (assignment_scores.length === 0 && quiz_scores.length === 0 && avg_assessment_score === null) {
    throw new Error('Please enter at least one assignment score, quiz score, or average score.');
  }
  if (avg_assessment_score !== null && (Number.isNaN(avg_assessment_score) || avg_assessment_score < 0 || avg_assessment_score > 100)) {
    throw new Error('Average score must be between 0 and 100.');
  }

  const prevRaw = form.previous_assessment_performance.trim();
  const previous_assessment_performance = prevRaw !== '' ? Number(prevRaw) : null;
  if (
    previous_assessment_performance !== null &&
    (Number.isNaN(previous_assessment_performance) || previous_assessment_performance < 0 || previous_assessment_performance > 100)
  ) {
    throw new Error('Previous score must be between 0 and 100.');
  }

  const topic_records = (form.topic_records || [])
    .filter((t) => String(t.topic_name || '').trim() !== '')
    .map((t) => {
      const qa = Number(t.questions_attempted);
      const ca = Number(t.correct_answers);
      const ia = Number(t.incorrect_answers);
      if (Number.isNaN(qa) || qa < 1) {
        throw new Error(`Topic '${t.topic_name}': questions attempted must be at least 1.`);
      }
      if (Number.isNaN(ca) || ca < 0 || Number.isNaN(ia) || ia < 0) {
        throw new Error(`Topic '${t.topic_name}': correct and incorrect answers cannot be negative.`);
      }
      if (ca + ia > qa) {
        throw new Error(`Topic '${t.topic_name}': correct + incorrect (${ca + ia}) cannot exceed questions (${qa}).`);
      }
      return {
        topic_name: t.topic_name.trim(),
        questions_attempted: qa,
        correct_answers: ca,
        incorrect_answers: ia,
      };
    });

  return {
    student_id: form.student_id.trim(),
    course: form.course.trim(),
    subject: form.subject.trim(),
    assignment_scores,
    quiz_scores,
    avg_assessment_score,
    number_of_attempts: Math.max(1, Number(form.number_of_attempts) || 1),
    correct_answers: Math.max(0, Number(form.correct_answers) || 0),
    incorrect_answers: Math.max(0, Number(form.incorrect_answers) || 0),
    practice_frequency: Math.max(0, Number(form.practice_frequency) || 0),
    previous_assessment_performance,
    late_submission_rate: Math.min(1, Math.max(0, Number(form.late_submission_rate) || 0)),
    previous_course_attempts: Math.min(6, Math.max(0, Number(form.previous_course_attempts) || 0)),
    topic_records,
  };
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [researchAudit, setResearchAudit] = useState(null);
  const [presets, setPresets] = useState(FALLBACK_PRESETS);
  const [activePresetId, setActivePresetId] = useState(null);
  const [form, setForm] = useState(() => payloadToForm(FALLBACK_PRESETS[1].payload));
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    let mounted = true;
    async function bootstrap() {
      try {
        const h = await api.getHealth();
        if (!mounted) return;
        setHealth(h);

        if (h.model_loaded) {
          const [infoRes, metricsRes, samplesRes, auditRes] = await Promise.allSettled([
            api.getModelInfo(),
            api.getModelMetrics(),
            api.getSampleScenarios(),
            api.getResearchAudit(),
          ]);
          if (!mounted) return;
          if (infoRes.status === 'fulfilled') setModelInfo(infoRes.value);
          if (metricsRes.status === 'fulfilled') setMetrics(metricsRes.value);
          if (samplesRes.status === 'fulfilled' && samplesRes.value?.scenarios?.length) {
            setPresets(samplesRes.value.scenarios);
          }
          if (auditRes.status === 'fulfilled') setResearchAudit(auditRes.value);
        }
      } catch {
        if (mounted) {
          setHealth(null);
          setError('Unable to reach the ML backend. Make sure the server is running on port 8000.');
        }
      }
    }
    bootstrap();
    return () => {
      mounted = false;
    };
  }, []);

  const runPrediction = useCallback(async (payload) => {
    setLoading(true);
    setError(null);
    try {
      const response = await api.predict(payload);
      setResult(response);
    } catch (err) {
      setError(err.message || 'Analysis failed. Please check your inputs and try again.');
    } finally {
      setLoading(false);
    }
  }, []);

  const handleSelectPreset = async (preset) => {
    setActivePresetId(preset.id);
    setForm(payloadToForm(preset.payload));
    await runPrediction(preset.payload);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setActivePresetId(null);
    try {
      const payload = formToPayload(form);
      await runPrediction(payload);
    } catch (err) {
      setError(err.message || 'Invalid student input.');
    }
  };

  const handleClear = () => {
    setActivePresetId(null);
    setForm({ ...EMPTY_FORM, topic_records: [] });
    setResult(null);
    setError(null);
  };

  return (
    <div className="app-container">
      <Header health={health} />

      {error && (
        <div className="error-box" role="alert">
          <AlertCircle size={17} style={{ flexShrink: 0, marginTop: 1 }} />
          <span>{error}</span>
        </div>
      )}

      {health && !health.model_loaded && (
        <div className="error-box" role="alert">
          <AlertCircle size={17} style={{ flexShrink: 0, marginTop: 1 }} />
          <span>{health.detail || 'Trained model is unavailable.'}</span>
        </div>
      )}

      <main>
        <AssessmentForm
          form={form}
          setForm={setForm}
          presets={presets}
          activePresetId={activePresetId}
          onSelectPreset={handleSelectPreset}
          onSubmit={handleSubmit}
          onClear={handleClear}
          loading={loading}
        />
        <DiagnosisResult result={result} loading={loading} />
      </main>

      <ModelInsights
        metrics={metrics}
        modelInfo={modelInfo}
        researchAudit={researchAudit}
        latestResult={result}
      />

      <footer className="app-footer">
        StudentMind AI · AI-Based Student Problem Diagnosis and Personalized Learning Support System
      </footer>
    </div>
  );
}
