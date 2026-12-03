import { useState } from 'react'
import { fmt, predict, readCif } from '../api.js'

export default function Predict({ properties }) {
  const [formula, setFormula] = useState('GaAs')
  const [property, setProperty] = useState('band_gap')
  const [includeLlms, setIncludeLlms] = useState(true)
  const [shots, setShots] = useState(5)
  const [modality, setModality] = useState('composition')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [crystal, setCrystal] = useState(null)
  const [copied, setCopied] = useState(false)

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
      setModality('description')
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
    setCopied(false)
    try {
      const usedModality = crystal ? modality : 'composition'
      setResult(await predict(formula, property, includeLlms, {
        modality: usedModality,
        cifText: crystal?.cleaned_cif || '',
        description: crystal?.description || '',
        shots,
      }))
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  async function copyPrompt() {
    if (!result?.prompt_preview) return
    try {
      await navigator.clipboard.writeText(result.prompt_preview)
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    } catch {
      setError('Could not copy to clipboard.')
    }
  }

  const isClassification = result?.task === 'classification'

  return (
    <>
      <h1>Predict a material property</h1>
      <form className="card" onSubmit={submit}>
        <label>
          Chemical formula
          <input
            value={formula}
            onChange={(e) => {
              setFormula(e.target.value)
              setCrystal(null)
              setModality('composition')
            }}
            required
            maxLength={100}
          />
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
          {includeLlms && (
            <select
              aria-label="Prompting shots"
              className="inline-select"
              value={shots}
              onChange={(e) => setShots(Number(e.target.value))}
            >
              <option value={5}>5-shot (diverse examples)</option>
              <option value={0}>0-shot</option>
            </select>
          )}
        </div>
      </form>

      <div className="card upload">
        <label>
          Or upload a CIF file (extracts formula, cleaned CIF, and crystal description)
          <input type="file" accept=".cif" onChange={upload} />
        </label>
        {crystal && (
          <div className="cif-info">
            <p>
              Read <b>{crystal.formula}</b> ({crystal.crystal_system}, space group <b>{crystal.space_group}</b>):
              {' '}{crystal.sites} sites, a = {fmt(crystal.a, 2)}, b = {fmt(crystal.b, 2)}, c = {fmt(crystal.c, 2)} Å,
              density = {fmt(crystal.density, 2)} g/cm³.
            </p>
            <div className="desc-box">
              <strong>Generated crystal description ({crystal.description_source}):</strong>
              <p>{crystal.description}</p>
            </div>
            <label>
              LLM input modality (for Qwen &amp; LLM4Mat-Bench prompt)
              <select value={modality} onChange={(e) => setModality(e.target.value)}>
                <option value="description">Crystal structure description (paper best)</option>
                <option value="cif">Cleaned CIF structure</option>
                <option value="composition">Chemical formula only</option>
              </select>
            </label>
            <p className="note">
              Classical ML and composition-trained T5/LLM-Prop still use the chemical formula; Qwen and the copyable prompt use your selected modality.
            </p>
          </div>
        )}
      </div>

      {error && <p className="error">{error}</p>}

      {result && (
        <>
          <h2>{properties.find((p) => p.key === result.property)?.name} of {result.formula}</h2>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Prediction ({result.unit})</th>
                  <th>{isClassification ? 'Test ROC AUC' : 'Test R²'}</th>
                  <th>Model size (MB)</th>
                  <th>Details / Raw LLM reply</th>
                </tr>
              </thead>
              <tbody>
                {result.rows.map((row) => (
                  <tr key={row.key + row.model}>
                    <td>{row.model}</td>
                    <td>{row.value === null ? row.note : <b>{fmt(row.value)}</b>}</td>
                    <td>{isClassification ? (row.roc_auc === null ? 'not evaluated' : fmt(row.roc_auc)) : (row.r2 === null ? 'not evaluated' : fmt(row.r2))}</td>
                    <td>{fmt(row.size_mb, 1)}</td>
                    <td className="note">
                      {row.raw_reply
                        ? <code>{row.raw_reply}</code>
                        : (row.note || (isClassification ? 'binary classifier (composition)' : 'numeric model (composition)'))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>
            {result.known
              ? (isClassification
                ? `Dataset ground truth: ${result.known.value >= 0.5 ? 'Metal (band gap = 0 eV)' : 'Non-metal (band gap > 0 eV)'} (${result.known.split} set).`
                : `Dataset value (DFT calculated): ${fmt(result.known.value)} ${result.unit}. This composition was in the ${result.known.split} set.`)
              : 'This composition is not in our dataset subset, so there is no value to compare against.'}
          </p>
          {result.prompt_preview && (
            <details className="card prompt-card">
              <summary>
                LLM4Mat-Bench JSON prompt ({result.shots}-shot, {result.modality})
                <button type="button" className="copy-btn" onClick={copyPrompt}>
                  {copied ? 'Copied!' : 'Copy prompt (test on GPT-4o / Gemini / Claude)'}
                </button>
              </summary>
              <pre>{result.prompt_preview}</pre>
            </details>
          )}
          <p className="note">Saved to history.</p>
        </>
      )}
    </>
  )
}
