import { useEffect, useState } from 'react'
import { fmt, getMaterials } from '../api.js'
import Tabs from './Tabs.jsx'

export default function Dataset({ properties, onInspectMaterial }) {
  const [property, setProperty] = useState('band_gap')
  const [search, setSearch] = useState('')
  const [data, setData] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    setError('')
    getMaterials(property, search)
      .then((d) => active && setData(d))
      .catch((e) => active && setError(e.message))
    return () => { active = false }
  }, [property, search])

  const propInfo = properties.find((p) => p.key === property)
  const unit = propInfo?.unit || ''

  return (
    <>
      <div className="page-intro">
        <h1>Materials Dataset Explorer</h1>
        <p>Browse the 10,000-material benchmark subsets and 80/10/10 train/validation/test splits, or click any material to run model predictions.</p>
      </div>

      <Tabs properties={properties} value={property} onChange={setProperty} />

      <div className="card">
        <label style={{ maxWidth: 340 }}>
          Search Formula (case sensitive)
          <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="e.g. Ga, Fe, Li, SiO2" />
        </label>
      </div>

      {error && <p className="error">{error}</p>}

      {data && (
        <>
          <p className="note">{data.total} materials matched. Showing up to 50 shortest formulas.</p>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Formula</th>
                  <th>DFT Value ({unit})</th>
                  <th>Dataset Split</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {data.rows.map((r, idx) => (
                  <tr key={`${r.formula}-${idx}`}>
                    <td><b>{r.formula}</b></td>
                    <td>{propInfo?.task === 'classification' ? (r.value >= 0.5 ? 'Metal (1)' : 'Non-metal (0)') : fmt(r.value)}</td>
                    <td><span className="badge badge-slate">{r.split}</span></td>
                    <td>
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => onInspectMaterial?.(r.formula, property)}
                      >
                        Predict
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  )
}
