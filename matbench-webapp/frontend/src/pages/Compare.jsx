import { useEffect, useState } from 'react'
import { fmt, getScores } from '../api.js'
import Tabs from './Tabs.jsx'

function BarChart({ title, rows, field }) {
  const top = Math.max(...rows.map((r) => r[field] ?? 0)) || 1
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
    </div>
  )
}

export default function Compare({ properties }) {
  const [property, setProperty] = useState('band_gap')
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
                <tr><th>Model</th><th>Type</th><th>MAE</th><th>R²</th><th>MAD:MAE</th><th>Train (s)</th><th>Predict (s/1000)</th><th>Size (MB)</th><th>RAM (MB)</th><th>VRAM (MB)</th><th>Parameters (M)</th><th>Hardware</th></tr>
              </thead>
              <tbody>
                {data.ours.map((r) => (
                  <tr key={r.model_key}>
                    <td>{r.model_name}</td><td>{r.kind}</td><td>{fmt(r.mae)}</td><td>{fmt(r.r2)}</td>
                    <td>{fmt(r.mad_mae, 2)}</td><td>{fmt(r.train_s, 1)}</td><td>{fmt(r.infer_s_per_1000, 2)}</td>
                    <td>{fmt(r.size_mb, 1)}</td><td>{fmt(r.ram_mb, 0)}</td><td>{fmt(r.vram_mb, 0)}</td><td>{fmt(r.params_m, 1)}</td><td>{r.hardware}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">
            Hardware differs between rows, so do not compare times directly.
            {property === 'bulk_modulus' && ' MAE is in log10(GPa).'}
          </p>
          <div className="charts">
            <BarChart title="MAD:MAE (higher is better)" rows={data.ours} field="mad_mae" />
            <BarChart title="Model size in MB (lower is better)" rows={data.ours} field="size_mb" />
          </div>
          {data.paper.length > 0 && (
            <>
              <h2>Reported in the LLM4Mat-Bench paper</h2>
              <p className="note">Authors' results on different data splits. For reference only.</p>
              <table>
                <thead><tr><th>Model</th><th>MAD:MAE</th></tr></thead>
                <tbody>
                  {data.paper.map((r) => (
                    <tr key={r.model_name}><td>{r.model_name}</td><td>{fmt(r.mad_mae)}</td></tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </>
      )}
    </>
  )
}
