const API_BASE = import.meta.env.VITE_API_BASE || '/api'

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options)
  if (!res.ok) {
    let detail = `Request failed (${res.status})`
    try {
      const err = await res.json()
      if (err?.detail) detail = typeof err.detail === 'string' ? err.detail : JSON.stringify(err.detail)
    } catch {
      // keep fallback message
    }
    throw new Error(detail)
  }
  return res.json()
}

export const api = {
  health: () => request('/health'),
  overview: () => request('/overview'),
  metrics: (model) => request(`/metrics/${model}`),
  misclassified: (model) => request(`/samples/misclassified/${model}`),
  architecture: () => request('/architecture'),

  predictCanvas: ({ image, mode, source = 'canvas', saveHistory = true }) =>
    request('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image, mode, source, save_history: saveHistory }),
    }),

  predictUpload: (file, mode = 'digits', saveHistory = true) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('mode', mode)
    fd.append('save_history', String(saveHistory))
    return request('/predict-upload', { method: 'POST', body: fd })
  },

  predictWord: ({ image, engine = 'segmentation', source = 'canvas', saveHistory = true }) =>
    request('/predict-word', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image, engine, source, save_history: saveHistory }),
    }),

  predictWordUpload: (file, engine = 'segmentation', saveHistory = true) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('engine', engine)
    fd.append('save_history', String(saveHistory))
    return request('/predict-word-upload', { method: 'POST', body: fd })
  },

  explain: ({ image, mode, targetClass = null, source = 'canvas' }) =>
    request('/explain', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image, mode, target_class: targetClass, source }),
    }),

  history: ({ limit = 100, modelMode = 'all', source = 'all' } = {}) => {
    const params = new URLSearchParams({ limit: String(limit) })
    if (modelMode && modelMode !== 'all') params.set('model_mode', modelMode)
    if (source && source !== 'all') params.set('source', source)
    return request(`/history?${params.toString()}`)
  },

  deleteHistoryItem: (id) => request(`/history/${id}`, { method: 'DELETE' }),
  clearHistory: () => request('/history', { method: 'DELETE' }),
  exportHistoryUrl: () => `${API_BASE}/history/export`,
}
