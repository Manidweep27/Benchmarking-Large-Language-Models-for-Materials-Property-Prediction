import { useEffect, useState } from 'react'
import { fmt, getBenchmarks } from '../api.js'
import Tabs from './Tabs.jsx'

function BarChart({ title, entries, labels, field }) {
  const vals = entries.map(([, m]) => Math.max(0, Number(m[field] ?? 0)))
  const top = Math.max(...vals, 1e-6)
  return (
    <div className="card">
      <h3>{title}</h3>
      {entries.map(([key, m]) => {
        const val = m[field]
        const width = val != null ? (100 * Math.max(0, Number(val))) / top : 0
        return (
          <div className="bar" key={key}>
            <span>{labels[key] || key}</span>
            <div><i style={{ width: `${width.toFixed(1)}%` }} /></div>
            <b>{fmt(val, 2)}</b>
          </div>
        )
      })}
    </div>
  )
}

export default function Compare({ properties }) {
  const [property, setProperty] = useState('band_gap')
  const [data, setData] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    setData(null)
    setError('')
    getBenchmarks(property)
      .then((d) => active && setData(d))
      .catch((e) => active && setError(e.message))
    return () => { active = false }
  }, [property])

  const isCls = data?.task === 'classification'
  const entries = data ? Object.entries(data.entry.models) : []

  return (
    <>
      <div className="page-intro">
        <h1>Accuracy vs. Resource Efficiency</h1>
        <p>Compare local models, GPU LLM evaluations, and published LLM4Mat-Bench baselines on the shared 80/10/10 split.</p>
      </div>

      <Tabs properties={properties} value={property} onChange={setProperty} />
      <div className="card" style={{ padding: '12px 16px', display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 8 }}>
        <span className="note" style={{ fontWeight: 600 }}>Export:</span>
        <a className="btn-secondary" href={`/download/results/${property}?format=csv`}>Benchmark Metrics (CSV)</a>
        <a className="btn-secondary" href={`/download/results/${property}?format=json`}>Benchmark Metrics (JSON)</a>
        <a className="btn-secondary" href={`/download/predictions/${property}`}>Test Split Predictions (CSV)</a>
        <a className="btn-secondary" href={`/download/dataset/${property}?split=all`}>Full Dataset Split (CSV)</a>
      </div>
      {error && <p className="error">{error}</p>}

      {data && (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <small>Dataset Split</small>
              <strong>{data.entry.n}</strong>
              <span>{data.entry.n_train} train / {data.entry.n_test} test ({data.machine})</span>
            </div>
            <div className="kpi-card">
              <small>Local Models</small>
              <strong>{entries.length}</strong>
              <span>Classical ML, CrabNet &amp; LLM-Prop</span>
            </div>
            <div className="kpi-card">
              <small>GPU LLM Runs</small>
              <strong>{data.llm.length}</strong>
              <span>T5-small / LLM-Prop / Qwen2.5-0.5B</span>
            </div>
            <div className="kpi-card">
              <small>Paper Reference Rows</small>
              <strong>{data.paper_rows.length}</strong>
              <span>LLM4Mat-Bench (2025)</span>
            </div>
          </div>

          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Family</th>
                  <th>Input Representation</th>
                  {isCls ? <><th>ROC AUC</th><th>Accuracy</th></> : <><th>MAE</th><th>RMSE</th><th>R²</th><th>MAD:MAE</th></>}
                  <th>Train (s)</th>
                  <th>Predict (s/1000)</th>
                  <th>RAM (MB)</th>
                  <th>Size (MB)</th>
                </tr>
              </thead>
              <tbody>
                {entries.map(([key, m]) => (
                  <tr key={key} className={['crabnet', 'textprop', 'catboost'].includes(key) ? 'highlight-row' : ''}>
                    <td><b>{data.models[key] || key}</b></td>
                    <td><span className="badge badge-slate">{data.model_meta[key]?.family || '-'}</span></td>
                    <td>{data.model_meta[key]?.input || '-'}</td>
                    {isCls ? (
                      <><td><b>{fmt(m.roc_auc)}</b></td><td>{fmt(m.accuracy)}</td></>
                    ) : (
                      <><td>{fmt(m.mae)}</td><td>{fmt(m.rmse)}</td><td>{fmt(m.r2)}</td><td><b>{fmt(m.mad_mae, 2)}</b></td></>
                    )}
                    <td>{fmt(m.train_s, 1)}</td>
                    <td>{fmt(m.infer_s_per_1000, 3)}</td>
                    <td>{fmt(m.ram_mb, 0)}</td>
                    <td>{fmt(m.size_mb, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="charts">
            {isCls ? (
              <>
                <BarChart title="ROC AUC (higher is better)" entries={entries} labels={data.models} field="roc_auc" />
                <BarChart title="Classification Accuracy (higher is better)" entries={entries} labels={data.models} field="accuracy" />
              </>
            ) : (
              <>
                <BarChart title="MAD:MAE (higher is better)" entries={entries} labels={data.models} field="mad_mae" />
                <BarChart title="R² Score (higher is better)" entries={entries} labels={data.models} field="r2" />
              </>
            )}
            <BarChart title="Inference Latency s / 1000 (lower is better)" entries={entries} labels={data.models} field="infer_s_per_1000" />
            <BarChart title="Model Size in MB (lower is better)" entries={entries} labels={data.models} field="size_mb" />
          </div>

          {data.llm.length > 0 && (
            <>
              <h2>Advanced LLM Experiments (GPU &amp; Few-Shot)</h2>
              <div className="scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Model</th><th>Method</th>
                      {isCls ? <><th>ROC AUC</th><th>Accuracy</th></> : <><th>MAE</th><th>R²</th><th>MAD:MAE</th></>}
                      <th>Train (s)</th><th>Predict (s/1000)</th><th>VRAM (MB)</th><th>Size (MB)</th><th>Params (M)</th><th>Hardware</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.llm.map((r, i) => (
                      <tr key={`${r.model}-${i}`}>
                        <td><b>{r.model}</b></td>
                        <td>{r.method}</td>
                        {isCls ? <><td>{fmt(r.roc_auc)}</td><td>{fmt(r.accuracy)}</td></> : <><td>{fmt(r.mae)}</td><td>{fmt(r.r2)}</td><td><b>{fmt(r.mad_mae, 2)}</b></td></>}
                        <td>{fmt(r.train_s, 0)}</td>
                        <td>{fmt(r.infer_s_per_1000, 2)}</td>
                        <td>{fmt(r.vram_mb, 0)}</td>
                        <td>{fmt(r.size_mb, 1)}</td>
                        <td>{fmt(r.params_m, 1)}</td>
                        <td>{r.hardware}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}

          {data.paper_rows.length > 0 && (
            <>
              <h2>LLM4Mat-Bench Paper Reference</h2>
              <div className="scroll">
                <table>
                  <thead>
                    <tr><th>Modality</th><th>Model</th>{isCls ? <th>ROC AUC</th> : <><th>MAD:MAE</th><th>MAE</th></>}<th>Dataset</th></tr>
                  </thead>
                  <tbody>
                    {data.paper_rows.map((r, i) => (
                      <tr key={`${r.modality}-${r.model}-${i}`}>
                        <td><span className="badge badge-teal">{r.modality}</span></td>
                        <td><b>{r.model}</b></td>
                        {isCls ? <td><b>{fmt(r.roc_auc)}</b></td> : <><td><b>{fmt(r.mad_mae)}</b></td><td>{fmt(r.mae)}</td></>}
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
