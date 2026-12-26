const API_BASE = import.meta.env.VITE_API_BASE_URL || '';

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }
  if (!response.ok) {
    const detail =
      (data && typeof data.detail === 'string' && data.detail) ||
      (data && Array.isArray(data.detail)
        ? data.detail.map((d) => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join('; ')
        : `Request failed with HTTP ${response.status}`);
    const err = new Error(detail);
    err.status = response.status;
    throw err;
  }
  return data;
}

export const api = {
  getHealth: () => request('/health'),
  getModelInfo: () => request('/model-info'),
  getModelMetrics: () => request('/model-metrics'),
  getResearchAudit: () => request('/research-audit'),
  getSampleScenarios: () => request('/sample-scenarios'),
  predict: (payload) =>
    request('/predict', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  figureUrl: (name) => `${API_BASE}/figures/${name}`,

  // Human Evaluation & Learning Gain endpoints
  getQuestionBank: () => request('/human-eval/question-bank'),
  submitPreTest: (payload) =>
    request('/human-eval/pre-test', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  submitIntervention: (payload) =>
    request('/human-eval/intervention', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  submitPostTest: (payload) =>
    request('/human-eval/post-test', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getHumanEvalRecords: (cohort = 'all') => request(`/human-eval/records?cohort=${cohort}`),
  getHumanEvalAnalytics: () => request('/human-eval/analytics'),
  clearSyntheticRecords: () =>
    request('/human-eval/synthetic', { method: 'DELETE' }),
  humanEvalReportUrl: (format = 'json', cohort = 'real') =>
    `${API_BASE}/human-eval/report?format=${format}&cohort=${cohort}`,
};
