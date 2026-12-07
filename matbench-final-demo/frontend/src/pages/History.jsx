import { useState } from 'react'
import { deleteLocalHistoryItem, fmt, loadLocalHistory } from '../api.js'

export default function History({ onInspectMaterial }) {
  const [items, setItems] = useState(() => loadLocalHistory())

  function remove(id) {
    setItems(deleteLocalHistoryItem(id))
  }

  return (
    <>
      <div className="page-intro">
        <h1>Prediction History</h1>
        <p>Recent predictions run in this browser, including ensemble values, model breakdowns, and DFT reference errors.</p>
      </div>

      {items.length === 0 && (
        <div className="card">
          <p className="note" style={{ margin: 0 }}>No predictions saved yet. Run a prediction on the Predict &amp; Inspect tab.</p>
        </div>
      )}

      {items.map((item) => (
        <div className="card" key={item.id}>
          <div className="entry-head">
            <b style={{ fontSize: 17 }}>{item.formula}</b>
            <span className="badge">{item.property_name} ({item.unit})</span>
            <span className="badge badge-teal">{item.source_mode}</span>
            <span className="note">{new Date(item.created_at).toLocaleString()}</span>
            <div style={{ marginLeft: 'auto', display: 'flex', gap: 8 }}>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onInspectMaterial?.(item.formula, item.property)}
              >
                Re-run
              </button>
              <button type="button" className="btn-secondary" onClick={() => remove(item.id)}>
                Delete
              </button>
            </div>
          </div>

          <p style={{ margin: '6px 0 10px' }}>
            <b>Ensemble:</b> {fmt(item.ensemble_prediction?.final_value)} {item.unit}
            {item.ensemble_prediction?.label ? ` (${item.ensemble_prediction.label})` : ''}
            {item.known && (
              <> &middot; <b>DFT Ref:</b> {item.known.label || `${fmt(item.known.value)} ${item.unit}`} ({item.known.split})</>
            )}
            {item.error_vs_known && (
              <> &middot; <b>|Error|:</b> {fmt(item.error_vs_known.abs_error)} {item.unit}</>
            )}
          </p>

          <div>
            {(item.rows || []).map((r) => (
              <span className="chip" key={r.key || r.model}>
                {r.model}: <b>{r.value == null ? (r.note || '-') : fmt(r.value)}</b>
              </span>
            ))}
          </div>
        </div>
      ))}
    </>
  )
}
