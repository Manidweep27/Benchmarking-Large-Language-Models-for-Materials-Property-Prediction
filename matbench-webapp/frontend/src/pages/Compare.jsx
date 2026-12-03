import { useEffect, useState } from 'react'
import { fmt, getScores } from '../api.js'
import Tabs from './Tabs.jsx'

function BarChart({ title, rows, field, threshold }) {
  const top = Math.max(...rows.map((r) => r[field] ?? 0), threshold || 0) || 1
  return (
    <div className="card">
      <h3>{title}</h3>
      {rows.map((r) => (
        <div className="bar" key={r.model_key}>
          <span>{r.model_name}</span>
          <div><i style={{ width: `${(100 * (r[field] ?? 0)) / top}%` }} /></div>
          <b>{fmt(r[field], 2)}</b>
        </div>
      ))}
      {threshold && (
        <p className="note">Paper threshold: MAD:MAE &ge; {threshold.toFixed(1)} indicates a strong predictive model.</p>
      )}
    </div>
  )
}

export default function Compare({ properties }) {
  const [property, setProperty] = useState('band_gap')
  const [modalityFilter, setModalityFilter] = useState('All')
  const [data, setData] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let current = true
    setData(null)
    setError('')
    getScores(property)
      .then((d) => current && setData(d))
      .catch((e) => current && setError(e.message))
    return () => { current = false }
  }, [property])

  const isClassification = data?.task === 'classification'
  const paperRows = (data?.paper || []).filter(
    (r) => modalityFilter === 'All' || r.modality === modalityFilter
  )

  return (
    <>
      <h1>Accuracy versus cost</h1>
      <Tabs properties={properties} value={property} onChange={setProperty} />
      {error && <p className="error">{error}</p>}
      {data && (
        <>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Type</th>
                  {isClassification ? (
                    <>
                      <th>ROC AUC</th>
                      <th>Accuracy</th>
                    </>
                  ) : (
                    <>
                      <th>MAE</th>
                      <th>R²</th>
                      <th>MAD:MAE</th>
                    </>
                  )}
                  <th>Valid %</th>
                  <th>Train (s)</th>
                  <th>Predict (s/1000)</th>
                  <th>Size (MB)</th>
                  <th>RAM (MB)</th>
                  <th>VRAM (MB)</th>
                  <th>Parameters (M)</th>
                  <th>Hardware</th>
                </tr>
              </thead>
              <tbody>
                {data.ours.map((r) => {
                  const validPct = r.invalid_pct === null || r.invalid_pct === undefined ? 100 : 100 - r.invalid_pct
                  return (
                    <tr key={r.model_key}>
                      <td>{r.model_name}</td>
                      <td>{r.kind}</td>
                      {isClassification ? (
                        <>
                          <td><b>{fmt(r.roc_auc)}</b></td>
                          <td>{fmt(r.accuracy)}</td>
                        </>
                      ) : (
                        <>
                          <td>{fmt(r.mae)}</td>
                          <td>{fmt(r.r2)}</td>
                          <td>
                            <b>{fmt(r.mad_mae, 2)}</b>
                            {r.mad_mae >= 5 && <span className="badge">good &ge;5</span>}
                          </td>
                        </>
                      )}
                      <td>{validPct.toFixed(1)}%</td>
                      <td>{fmt(r.train_s, 1)}</td>
                      <td>{fmt(r.infer_s_per_1000, 2)}</td>
                      <td>{fmt(r.size_mb, 1)}</td>
                      <td>{fmt(r.ram_mb, 0)}</td>
                      <td>{fmt(r.vram_mb, 0)}</td>
                      <td>{fmt(r.params_m, 1)}</td>
                      <td>{r.hardware}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <p className="note">
            Hardware differs between rows, so do not compare times directly.
            {property === 'bulk_modulus' && ' MAE is in log10(GPa).'}
            {isClassification && ' Metal vs. Non-metal is derived from band_gap.csv (1 = metal with band gap 0 eV).'}
          </p>
          <div className="charts">
            {isClassification ? (
              <BarChart title="ROC AUC (higher is better)" rows={data.ours} field="roc_auc" />
            ) : (
              <BarChart title="MAD:MAE (higher is better)" rows={data.ours} field="mad_mae" threshold={5.0} />
            )}
            <BarChart title="Model size in MB (lower is better)" rows={data.ours} field="size_mb" />
          </div>
          {data.paper.length > 0 && (
            <>
              <h2>Reported in the LLM4Mat-Bench paper</h2>
              <p className="note">
                Authors&apos; results across Composition, CIF, and Crystal Description inputs (different data splits from ours; reference only).
              </p>
              <div className="tabs">
                {['All', 'Comp.', 'CIF', 'Descr.'].map((mod) => (
                  <button
                    key={mod}
                    type="button"
                    className={modalityFilter === mod ? 'on' : ''}
                    onClick={() => setModalityFilter(mod)}
                  >
                    {mod}
                  </button>
                ))}
              </div>
              <div className="scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Modality</th>
                      <th>Model</th>
                      {isClassification ? <th>ROC AUC</th> : <><th>MAD:MAE</th><th>MAE</th></>}
                      <th>Dataset</th>
                    </tr>
                  </thead>
                  <tbody>
                    {paperRows.map((r) => (
                      <tr key={r.modality + r.model_name}>
                        <td><span className="chip">{r.modality}</span></td>
                        <td>{r.model_name}</td>
                        {isClassification ? (
                          <td><b>{fmt(r.roc_auc)}</b></td>
                        ) : (
                          <>
                            <td><b>{fmt(r.mad_mae)}</b></td>
                            <td>{fmt(r.mae)}</td>
                          </>
                        )}
                        <td className="note">{r.note}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </>
      )}
    </>
  )
}
