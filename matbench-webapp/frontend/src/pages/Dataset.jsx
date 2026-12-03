import { useEffect, useState } from 'react'
import { fmt, getMaterials } from '../api.js'
import Tabs from './Tabs.jsx'

export default function Dataset({ properties }) {
  const [property, setProperty] = useState('band_gap')
  const [search, setSearch] = useState('')
  const [data, setData] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let current = true
    setError('')
    getMaterials(property, search)
      .then((d) => current && setData(d))
      .catch((e) => current && setError(e.message))
    return () => { current = false }
  }, [property, search])

  const unit = properties.find((p) => p.key === property)?.unit
  return (
    <>
      <h1>Materials dataset</h1>
      <Tabs properties={properties} value={property} onChange={setProperty} />
      <div className="card">
        <label>
          Search formula (case sensitive)
          <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="e.g. Ga" />
        </label>
      </div>
      {error && <p className="error">{error}</p>}
      {data && (
        <>
          <p>{data.total} materials found. Showing up to 50.</p>
          <div className="scroll">
            <table>
              <thead><tr><th>Formula</th><th>Value ({unit})</th><th>Used for</th></tr></thead>
              <tbody>
                {data.rows.map((r) => (
                  <tr key={r.formula}><td>{r.formula}</td><td>{fmt(r.value)}</td><td>{r.split}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  )
}
