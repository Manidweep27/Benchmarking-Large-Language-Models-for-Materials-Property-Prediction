const HISTORY_KEY = 'matbench_prediction_history_v1'

async function request(url, options) {
  let response
  try {
    response = await fetch(url, options)
  } catch {
    throw new Error('Cannot reach the Flask backend (expected on http://127.0.0.1:5000).')
  }
  if (response.status === 204) return null
  const data = await response.json().catch(() => null)
  if (!response.ok || data === null) {
    throw new Error(data?.error || 'Server error. Ensure python app.py is running.')
  }
  return data
}

export const getHealth = () => request('/api/health')
export const getProperties = () => request('/api/properties')

export const predictPayload = (payload) =>
  request('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })

export const readCif = (content) =>
  request('/api/cif', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ content }),
  })

export const getBenchmarks = (property) =>
  request(`/api/benchmarks?property=${encodeURIComponent(property)}`)

export const getMaterials = (property, search = '') =>
  request(`/api/materials?property=${encodeURIComponent(property)}&search=${encodeURIComponent(search)}`)

export const fetchSampleText = async (filename) => {
  const resp = await fetch(`/samples/${filename}`)
  if (!resp.ok) throw new Error(`Could not load sample ${filename}`)
  return resp.text()
}

export function loadLocalHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY)
    return raw ? JSON.parse(raw) : []
  } catch {
    return []
  }
}

export function saveLocalHistoryItem(result) {
  if (!result || result.items) return
  try {
    const existing = loadLocalHistory()
    const entry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      created_at: new Date().toISOString(),
      formula: result.formula,
      property: result.property,
      property_name: result.property_name,
      unit: result.unit,
      task: result.task,
      source_mode: result.source_mode || 'Composition formula',
      ensemble_prediction: result.ensemble_prediction,
      known: result.known,
      error_vs_known: result.error_vs_known,
      rows: (result.rows || []).map((r) => ({
        key: r.key,
        model: r.model,
        value: r.value,
        note: r.note,
        label: r.label,
      })),
    }
    const updated = [entry, ...existing].slice(0, 30)
    localStorage.setItem(HISTORY_KEY, JSON.stringify(updated))
  } catch {
    // Ignore storage quota errors
  }
}

export function deleteLocalHistoryItem(id) {
  try {
    const updated = loadLocalHistory().filter((item) => item.id !== id)
    localStorage.setItem(HISTORY_KEY, JSON.stringify(updated))
    return updated
  } catch {
    return []
  }
}

export const fmt = (value, digits = 3) =>
  value === null || value === undefined || Number.isNaN(Number(value))
    ? '-'
    : Number(value).toFixed(digits)
