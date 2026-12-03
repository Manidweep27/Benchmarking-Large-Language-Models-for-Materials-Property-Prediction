import { useState } from 'react'
import { fmt, predict, readCif } from '../api.js'

export default function Predict({ properties }) {
  const [formula, setFormula] = useState('GaAs')
  const [property, setProperty] = useState('band_gap')
  const [includeLlms, setIncludeLlms] = useState(true)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [crystal, setCrystal] = useState(null)

  async function upload(event) {
    const file = event.target.files[0]
    if (!file) return
    setError('')
    setResult(null)
    setCrystal(null)
    try {
      const info = await readCif(await file.text())
      setCrystal(info)
      setFormula(info.formula)
    } catch (e) {
      setError(e.message)
    }
    event.target.value = ''
  }

  async function submit(event) {
    event.preventDefault()
    setLoading(true)
    setError('')
    setResult(null)
    try {
      setResult(await predict(formula, property, includeLlms))
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <>
      <h1>Predict a material property</h1>
      <form className="card" onSubmit={submit}>
        <label>
          Chemical formula
          <input value={formula} onChange={(e) => { setFormula(e.target.value); setCrystal(null) }} required maxLength={100} />
        </label>
        <label>
          Property
          <select value={property} onChange={(e) => setProperty(e.target.value)}>
            {properties.map((p) => (
              <option key={p.key} value={p.key}>{p.name} ({p.unit})</option>
            ))}
          </select>
        </label>
        <button disabled={loading}>{loading ? 'Predicting…' : 'Predict'}</button>
        <div className="check">
          <input id="llm" type="checkbox" checked={includeLlms} onChange={(e) => setIncludeLlms(e.target.checked)} />
          <label htmlFor="llm">Include LLMs (slower)</label>
        </div>
      </form>

      <div className="card upload">
        <label>
          Or upload a CIF file (the formula is read from it)
          <input type="file" accept=".cif" onChange={upload} />
        </label>
        {crystal && (
          <p>
            Read <b>{crystal.formula}</b>: space group {crystal.space_group}, {crystal.sites} sites,
            a = {fmt(crystal.a, 2)}, b = {fmt(crystal.b, 2)}, c = {fmt(crystal.c, 2)} Å.
            <br />
            <span className="note">Now click Predict. The models use only the formula, not the structure.</span>
          </p>
        )}
      </div>

      {error && <p className="error">{error}</p>}

      {result && (
        <>
          <h2>{properties.find((p) => p.key === result.property)?.name} of {result.formula}</h2>
          <div className="scroll">
            <table>
              <thead>
                <tr><th>Model</th><th>Prediction ({result.unit})</th><th>Test R²</th><th>Model size (MB)</th></tr>
              </thead>
              <tbody>
                {result.rows.map((row) => (
                  <tr key={row.key}>
                    <td>{row.model}</td>
                    <td>{row.value === null ? row.note : <b>{fmt(row.value)}</b>}</td>
                    <td>{row.r2 === null ? 'not evaluated' : fmt(row.r2)}</td>
                    <td>{fmt(row.size_mb, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>
            {result.known
              ? `Dataset value (DFT calculated): ${fmt(result.known.value)} ${result.unit}. This composition was in the ${result.known.split} set.`
              : 'This composition is not in our dataset subset, so there is no value to compare against.'}
          </p>
          <p className="note">Predictions use composition only. Saved to history.</p>
        </>
      )}
    </>
  )
}
