import React from 'react';
import { Plus, Trash2, Loader2, Search } from 'lucide-react';

const COURSE_OPTIONS = ['AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'FFF', 'GGG'];

export default function AssessmentForm({
  form,
  setForm,
  presets,
  activePresetId,
  onSelectPreset,
  onSubmit,
  onClear,
  loading,
}) {
  const updateField = (key, value) => {
    setForm((prev) => ({ ...prev, [key]: value }));
  };

  const updateTopic = (idx, key, value) => {
    setForm((prev) => ({
      ...prev,
      topic_records: prev.topic_records.map((row, i) =>
        i === idx ? { ...row, [key]: value } : row
      ),
    }));
  };

  const addTopic = () => {
    setForm((prev) => ({
      ...prev,
      topic_records: [
        ...prev.topic_records,
        { topic_name: '', questions_attempted: 10, correct_answers: 7, incorrect_answers: 3 },
      ],
    }));
  };

  const removeTopic = (idx) => {
    setForm((prev) => ({
      ...prev,
      topic_records: prev.topic_records.filter((_, i) => i !== idx),
    }));
  };

  return (
    <>
      {/* Section 1: Quick Test Examples */}
      <section className="panel" aria-label="Quick Test Examples">
        <h2 className="panel-heading">Quick Test Examples</h2>
        <div className="examples-row">
          {presets.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className={`example-btn ${activePresetId === preset.id ? 'active' : ''}`}
              onClick={() => onSelectPreset(preset)}
              disabled={loading}
            >
              {preset.label}
            </button>
          ))}
        </div>
      </section>

      {/* Section 2: Student Assessment */}
      <section className="panel" aria-label="Student Assessment">
        <h2 className="panel-heading">Student Assessment</h2>
        <p className="panel-subtext">
          Enter student performance details below to analyze learning support needs.
        </p>

        <form onSubmit={onSubmit} noValidate>
          <div className="form-group-block">
            <h3 className="form-group-title">Student Information</h3>
            <div className="grid-3">
              <div className="field">
                <label htmlFor="student_id">Student ID</label>
                <input
                  id="student_id"
                  type="text"
                  value={form.student_id}
                  onChange={(e) => updateField('student_id', e.target.value)}
                  placeholder="e.g., STU-101"
                  required
                />
              </div>
              <div className="field">
                <label htmlFor="course">Course</label>
                <select
                  id="course"
                  value={form.course}
                  onChange={(e) => updateField('course', e.target.value)}
                >
                  {COURSE_OPTIONS.map((code) => (
                    <option key={code} value={code}>
                      Course {code}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="subject">Subject</label>
                <input
                  id="subject"
                  type="text"
                  value={form.subject}
                  onChange={(e) => updateField('subject', e.target.value)}
                  placeholder="e.g., Database Systems"
                  required
                />
              </div>
            </div>
          </div>

          <div className="form-group-block">
            <h3 className="form-group-title">Academic Performance</h3>
            <div className="grid-2">
              <div className="field">
                <label htmlFor="assignment_scores">Assignment Scores</label>
                <input
                  id="assignment_scores"
                  type="text"
                  value={form.assignment_scores}
                  onChange={(e) => updateField('assignment_scores', e.target.value)}
                  placeholder="e.g., 78, 72, 74"
                />
                <span className="field-help">Scores from 0 to 100, separated by commas</span>
              </div>
              <div className="field">
                <label htmlFor="quiz_scores">Quiz Scores</label>
                <input
                  id="quiz_scores"
                  type="text"
                  value={form.quiz_scores}
                  onChange={(e) => updateField('quiz_scores', e.target.value)}
                  placeholder="e.g., 80, 62, 58"
                />
                <span className="field-help">Scores from 0 to 100, separated by commas</span>
              </div>
            </div>

            <div className="grid-4">
              <div className="field">
                <label htmlFor="avg_assessment_score">Average Score</label>
                <input
                  id="avg_assessment_score"
                  type="number"
                  step="0.1"
                  min="0"
                  max="100"
                  value={form.avg_assessment_score}
                  onChange={(e) => updateField('avg_assessment_score', e.target.value)}
                  placeholder="Auto"
                />
              </div>
              <div className="field">
                <label htmlFor="previous_assessment_performance">Previous Score</label>
                <input
                  id="previous_assessment_performance"
                  type="number"
                  step="0.1"
                  min="0"
                  max="100"
                  value={form.previous_assessment_performance}
                  onChange={(e) => updateField('previous_assessment_performance', e.target.value)}
                  placeholder="e.g., 74"
                />
              </div>
              <div className="field">
                <label htmlFor="number_of_attempts">Attempts</label>
                <input
                  id="number_of_attempts"
                  type="number"
                  min="1"
                  max="50"
                  value={form.number_of_attempts}
                  onChange={(e) => updateField('number_of_attempts', e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="practice_frequency">Study Sessions / Week</label>
                <input
                  id="practice_frequency"
                  type="number"
                  step="0.1"
                  min="0"
                  max="21"
                  value={form.practice_frequency}
                  onChange={(e) => updateField('practice_frequency', e.target.value)}
                />
              </div>
            </div>

            <div className="grid-2">
              <div className="field">
                <label htmlFor="correct_answers">Total Correct Answers</label>
                <input
                  id="correct_answers"
                  type="number"
                  min="0"
                  value={form.correct_answers}
                  onChange={(e) => updateField('correct_answers', e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="incorrect_answers">Total Incorrect Answers</label>
                <input
                  id="incorrect_answers"
                  type="number"
                  min="0"
                  value={form.incorrect_answers}
                  onChange={(e) => updateField('incorrect_answers', e.target.value)}
                />
              </div>
            </div>
          </div>

          <div className="form-group-block">
            <h3 className="form-group-title">Topic Breakdown</h3>
            {form.topic_records.length > 0 && (
              <div className="topic-head">
                <span>Topic Name</span>
                <span>Questions</span>
                <span>Correct</span>
                <span>Incorrect</span>
                <span />
              </div>
            )}
            {form.topic_records.map((rec, idx) => (
              <div className="topic-grid" key={idx}>
                <input
                  className="topic-name-input"
                  type="text"
                  aria-label={`Topic ${idx + 1} name`}
                  value={rec.topic_name}
                  onChange={(e) => updateTopic(idx, 'topic_name', e.target.value)}
                  placeholder="Topic name"
                />
                <input
                  type="number"
                  aria-label={`Topic ${idx + 1} questions attempted`}
                  min="1"
                  value={rec.questions_attempted}
                  onChange={(e) => updateTopic(idx, 'questions_attempted', e.target.value)}
                />
                <input
                  type="number"
                  aria-label={`Topic ${idx + 1} correct answers`}
                  min="0"
                  value={rec.correct_answers}
                  onChange={(e) => updateTopic(idx, 'correct_answers', e.target.value)}
                />
                <input
                  type="number"
                  aria-label={`Topic ${idx + 1} incorrect answers`}
                  min="0"
                  value={rec.incorrect_answers}
                  onChange={(e) => updateTopic(idx, 'incorrect_answers', e.target.value)}
                />
                <button
                  type="button"
                  className="icon-remove"
                  title="Remove topic"
                  aria-label={`Remove topic ${idx + 1}`}
                  onClick={() => removeTopic(idx)}
                >
                  <Trash2 size={14} />
                </button>
              </div>
            ))}
            <button type="button" className="add-btn" onClick={addTopic}>
              <Plus size={14} />
              Add Topic
            </button>
          </div>

          <div className="action-row">
            <button type="submit" className="btn-primary" disabled={loading}>
              {loading ? (
                <>
                  <Loader2 size={17} className="spin" />
                  Analyzing...
                </>
              ) : (
                <>
                  <Search size={17} />
                  Analyze Student
                </>
              )}
            </button>
            <button type="button" className="btn-secondary" onClick={onClear} disabled={loading}>
              Clear
            </button>
          </div>
        </form>
      </section>
    </>
  );
}
