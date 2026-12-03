import { useEffect, useState } from 'react'
import { deleteHistory, fmt, getHistory } from '../api.js'

export default function History({ properties }) {
  const [items, setItems] = useState(null)
  const [error, setError] = useState('')

  const refresh = () => getHistory().then(setItems).catch((e) => setError(e.message))
  useEffect(() => { refresh() }, [])

  async function remove(id) {
    try {
      await deleteHistory(id)
      await refresh()
    } catch (e) {
      setError(e.message)
    }
  }

  return (
    <>
      <h1>Prediction history</h1>
      {error && <p className="error">{error}</p>}
      {items?.length === 0 && <p>No predictions yet.</p>}
      {items?.map((item) => {
        const info = properties.find((p) => p.key === item.property)
        return (
          <div className="card entry" key={item.id}>
            <div className="entry-head">
              <b>{item.formula}</b>
              <span>{info?.name} ({info?.unit})</span>
              <span className="note">{new Date(item.created_at).toLocaleString()}</span>
              <button onClick={() => remove(item.id)}>Delete</button>
            </div>
            <p>
              {item.results.map((r) => (
                <span className="chip" key={r.model_name}>
                  {r.model_name}: <b>{r.value === null ? (r.raw_reply || r.note) : fmt(r.value)}</b>
                  {r.value !== null && info?.task === 'classification' && r.note ? ` (${r.note.split(' ')[0]})` : ''}
                </span>
              ))}
            </p>
          </div>
        )
      })}
    </>
  )
}
