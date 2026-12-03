// All calls to the Flask backend are kept here.
async function request(url, options) {
  let response
  try {
    response = await fetch(url, options)
  } catch {
    throw new Error('Cannot reach the server.')
  }
  if (response.status === 204) return null
  const data = await response.json().catch(() => null)
  if (!response.ok || data === null) {
    throw new Error(data?.error || 'Server error. Is the backend running? Check its terminal.')
  }
  return data
}

export const getProperties = () => request('/api/properties')
export const predict = (formula, property, includeLlms, options = {}) =>
  request('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      formula,
      property,
      include_llms: includeLlms,
      modality: options.modality || 'composition',
      cif_text: options.cifText || '',
      description: options.description || '',
      shots: options.shots ?? 5,
    }),
  })
export const readCif = (content) =>
  request('/api/cif', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ content }),
  })
export const getScores = (property) => request(`/api/scores?property=${property}`)
export const getHistory = () => request('/api/history')
export const deleteHistory = (id) => request(`/api/history/${id}`, { method: 'DELETE' })
export const getMaterials = (property, search) =>
  request(`/api/materials?property=${property}&search=${encodeURIComponent(search)}`)

export const fmt = (value, digits = 3) =>
  value === null || value === undefined ? '-' : Number(value).toFixed(digits)
