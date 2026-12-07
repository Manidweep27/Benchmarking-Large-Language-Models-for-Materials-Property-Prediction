import { useEffect, useState } from 'react'
import {
  fetchSampleText,
  fmt,
  predictPayload,
  readCif,
  saveLocalHistoryItem,
} from '../api.js'

const STOICH_COLORS = ['#16325b', '#0f766e', '#d97706', '#2563eb', '#7c3aed', '#be123c', '#059669']
const QUICK_FORMULAS = ['GaAs', 'SiO2', 'Fe2O3', 'LiFePO4', 'TiO2', 'NaCl']

function familyBadgeClass(key) {
  if (['textprop', 'llmprop_hf', 't5_hf', 'qwen_fewshot'].includes(key)) return 'badge-teal'
  if (key === 'crabnet') return 'badge-gold'
  return 'badge-slate'
}

function barColorClass(key) {
  if (['textprop', 'llmprop_hf', 't5_hf', 'qwen_fewshot'].includes(key)) return 'is-llm'
  if (key === 'crabnet') return 'is-crabnet'
  return ''
}

function SingleResultView({ res }) {
  const [inspectorTab, setInspectorTab] = useState('prop')
  const [copied, setCopied] = useState(false)

  const isCls = res.task === 'classification'
  const rows = res.rows || []
  const activeRows = rows.filter((r) => r.value !== null && r.value !== undefined)
  const ensVal = res.ensemble_prediction?.final_value
  const knownVal = res.known ? res.known.value : (res.file_target ?? null)

  let bestModelName = '-'
  const scored = activeRows.filter((r) => r.stats)
  if (scored.length) {
    const sorted = [...scored].sort((a, b) => (
      isCls
        ? (b.stats.roc_auc ?? 0) - (a.stats.roc_auc ?? 0)
        : (a.stats.mae ?? 999) - (b.stats.mae ?? 999)
    ))
    bestModelName = sorted[0].model
  } else if (activeRows.length) {
    bestModelName = activeRows[0].model
  }

  const chartValues = activeRows.map((r) => Number(r.value))
  if (ensVal !== null && ensVal !== undefined) chartValues.push(Number(ensVal))
  if (knownVal !== null && knownVal !== undefined) chartValues.push(Number(knownVal))
  const minVal = isCls ? 0 : Math.min(0, ...chartValues)
  const maxVal = isCls ? 1 : Math.max(1e-6, ...chartValues)
  const span = Math.max(1e-6, maxVal - minVal)
  const pct = (v) => Math.max(0, Math.min(100, ((Number(v) - minVal) / span) * 100))

  const rawReplies = rows
    .filter((r) => r.raw_reply)
    .map((r) => `${r.model}:\n${r.raw_reply}`)
    .join('\n\n')

  const activeText = inspectorTab === 'prop'
    ? (res.inputs_received?.prompt_preview || '')
    : inspectorTab === 'paper'
      ? (res.inputs_received?.paper_prompt_preview || '')
      : `${rawReplies ? `Raw Replies:\n${rawReplies}\n\n` : ''}${JSON.stringify(res, null, 2)}`

  async function copyInspector() {
    try {
      await navigator.clipboard.writeText(activeText)
      setCopied(true)
      setTimeout(() => setCopied(false), 1400)
    } catch {
      setCopied(false)
    }
  }

  const cif = res.cif_metadata
  const descr = res.inputs_received?.description

  return (
    <div>
      <div className="result-hero">
        <div>
          <div className="hero-eyebrow">
            <span className="hero-pill">{res.source_mode || res.inputs_received?.modality || 'Composition'}</span>
            <span className="hero-pill">{res.property_name}</span>
            <span className="hero-pill">{res.task}</span>
          </div>
          <div className="hero-main-value">
            {res.formula} &rarr; {fmt(ensVal)} {res.unit}
            {res.ensemble_prediction?.label ? ` · ${res.ensemble_prediction.label}` : ''}
          </div>
          <div className="hero-sub">
            {res.ensemble_prediction?.method} &middot; Inter-model spread: &plusmn;{fmt(res.ensemble_prediction?.spread_std)} {res.unit}
          </div>
        </div>

        {res.known ? (
          <div className="hero-ref-box">
            <div className="ref-title">DFT Reference ({res.known.split} split)</div>
            <div className="ref-val">
              {res.known.label ? `${res.known.label} (${fmt(res.known.value)})` : `${fmt(res.known.value)} ${res.unit}`}
            </div>
            {res.error_vs_known && (
              <div className="hero-ref-metrics">
                <span>|Error|: {fmt(res.error_vs_known.abs_error)} {res.unit}</span>
                <span>Signed: {res.error_vs_known.signed_error >= 0 ? '+' : ''}{fmt(res.error_vs_known.signed_error)}</span>
                {res.error_vs_known.pct_error !== null && <span>Rel: {fmt(res.error_vs_known.pct_error, 1)}%</span>}
              </div>
            )}
          </div>
        ) : res.file_target !== undefined && res.file_target !== null ? (
          <div className="hero-ref-box">
            <div className="ref-title">Uploaded File Target</div>
            <div className="ref-val">{fmt(res.file_target)} {res.unit}</div>
          </div>
        ) : (
          <div className="hero-ref-box">
            <div className="ref-title">Out-of-Subset Material</div>
            <div className="ref-val" style={{ fontSize: 16 }}>Novel / Unlisted Composition</div>
            <div className="hero-ref-metrics"><span>Not present in 10k benchmark split</span></div>
          </div>
        )}
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <small>Ensemble Prediction</small>
          <strong>{fmt(ensVal)} {res.unit}</strong>
          <span>{activeRows.length} active models aggregated</span>
        </div>
        <div className="kpi-card">
          <small>Inter-Model Spread (&sigma;)</small>
          <strong>&plusmn;{fmt(res.ensemble_prediction?.spread_std)}</strong>
          <span>Agreement across ML, GNN &amp; LLM</span>
        </div>
        <div className="kpi-card">
          <small>Top Evaluated Model</small>
          <strong style={{ fontSize: 17 }}>{bestModelName}</strong>
          <span>Ranked by held-out test {isCls ? 'ROC AUC' : 'MAE'}</span>
        </div>
        <div className="kpi-card">
          <small>Active Modality</small>
          <strong style={{ fontSize: 17, textTransform: 'capitalize' }}>{res.inputs_received?.modality || 'composition'}</strong>
          <span>Canonical: {res.canonical_formula}</span>
        </div>
      </div>

      <div className="card card-teal">
        <h3>Material, Stoichiometry &amp; Crystal Structure</h3>
        <div className="stoich-bar">
          {(res.composition_breakdown || []).map((el, idx) => (
            <div
              key={el.element}
              className="stoich-seg"
              style={{
                width: `${(el.fraction * 100).toFixed(2)}%`,
                background: STOICH_COLORS[idx % STOICH_COLORS.length],
              }}
              title={`${el.element}: ${(el.fraction * 100).toFixed(1)}%`}
            />
          ))}
        </div>
        <div className="pills">
          <span className="badge">Formula: {res.formula}</span>
          <span className="badge badge-slate">Canonical: {res.canonical_formula}</span>
          {res.molar_mass != null && <span className="badge badge-slate">Molar Mass: {fmt(res.molar_mass, 2)} g/mol</span>}
          {(res.composition_breakdown || []).map((el, idx) => (
            <span
              key={el.element}
              className="badge"
              style={{
                background: `${STOICH_COLORS[idx % STOICH_COLORS.length]}15`,
                color: STOICH_COLORS[idx % STOICH_COLORS.length],
              }}
            >
              {el.element}: {fmt(el.fraction * 100, 1)}% ({el.count})
            </span>
          ))}
          {cif && <span className="badge badge-teal">CIF Structure Parsed</span>}
          {descr && <span className="badge badge-green">Crystal Text Active</span>}
        </div>

        {cif && (
          <div className="meta-grid">
            <div className="meta-box"><small>Crystal System</small><strong>{cif.crystal_system || '-'}</strong></div>
            <div className="meta-box">
              <small>Space Group</small>
              <strong>{cif.space_group || '-'}{cif.space_group_number ? ` (#${cif.space_group_number})` : ''}</strong>
            </div>
            <div className="meta-box"><small>Lattice (a, b, c Å)</small><strong>{fmt(cif.a, 2)}, {fmt(cif.b, 2)}, {fmt(cif.c, 2)}</strong></div>
            <div className="meta-box"><small>Angles (&alpha;, &beta;, &gamma;°)</small><strong>{fmt(cif.alpha, 1)}, {fmt(cif.beta, 1)}, {fmt(cif.gamma, 1)}</strong></div>
            <div className="meta-box">
              <small>Volume / Density</small>
              <strong>{cif.volume ? `${fmt(cif.volume, 2)} Å³` : '-'}{cif.density ? ` · ${fmt(cif.density, 2)} g/cm³` : ''}</strong>
            </div>
            <div className="meta-box"><small>Atomic Sites</small><strong>{cif.sites ?? '-'}</strong></div>
          </div>
        )}

        {descr && (
          <div className="descr-callout">
            <b>Crystal Text Description{res.generated_description_from_cif ? ' (Auto-generated from CIF)' : ''}:</b>{' '}
            {descr}
          </div>
        )}
      </div>

      <div className="card">
        <h3>
          Prediction Comparison Across Models{' '}
          {knownVal !== null && knownVal !== undefined && (
            <span className="note" style={{ fontWeight: 500 }}>(Red line = DFT / Target Reference)</span>
          )}
        </h3>
        <div className="pred-chart-wrap">
          {activeRows.map((r) => (
            <div className="pred-bar-row" key={r.key}>
              <div className="pred-bar-label" title={r.model}>{r.model}</div>
              <div className="pred-bar-track">
                <div className={`pred-bar-fill ${barColorClass(r.key)}`} style={{ width: `${pct(r.value).toFixed(2)}%` }} />
                {knownVal !== null && knownVal !== undefined && (
                  <div className="ref-marker" style={{ left: `${pct(knownVal).toFixed(2)}%` }} />
                )}
              </div>
              <div className="pred-bar-val">{fmt(r.value)} {res.unit}</div>
            </div>
          ))}
          {ensVal !== null && ensVal !== undefined && (
            <div className="pred-bar-row">
              <div className="pred-bar-label"><b>Unified Ensemble</b></div>
              <div className="pred-bar-track">
                <div className="pred-bar-fill is-ensemble" style={{ width: `${pct(ensVal).toFixed(2)}%` }} />
                {knownVal !== null && knownVal !== undefined && (
                  <div className="ref-marker" style={{ left: `${pct(knownVal).toFixed(2)}%` }} />
                )}
              </div>
              <div className="pred-bar-val">{fmt(ensVal)} {res.unit}</div>
            </div>
          )}
        </div>
      </div>

      <h2>Detailed Model Breakdown ({res.property_name} of {res.formula})</h2>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Family</th>
              <th>Input Used</th>
              <th>Prediction ({res.unit})</th>
              {knownVal !== null && knownVal !== undefined && <th>Error vs Ref</th>}
              {isCls ? (
                <><th>ROC AUC</th><th>Accuracy</th></>
              ) : (
                <><th>Test R²</th><th>MAD:MAE</th><th>Test MAE</th><th>Test RMSE</th></>
              )}
              <th>Footprint</th>
              <th>Details / Notes</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const hasVal = r.value !== null && r.value !== undefined
              const compute = [
                r.stats?.size_mb != null ? `${fmt(r.stats.size_mb, 2)} MB` : null,
                r.stats?.infer_s_per_1000 != null ? `${fmt(r.stats.infer_s_per_1000, 3)} s/1k` : null,
                r.stats?.params_m ? `${fmt(r.stats.params_m, 2)}M params` : null,
              ].filter(Boolean).join(' · ') || '-'

              return (
                <tr key={r.key} className={['textprop', 'crabnet', 'qwen_fewshot', 't5_hf', 'llmprop_hf'].includes(r.key) ? 'highlight-row' : ''}>
                  <td><b>{r.model}</b></td>
                  <td><span className={`badge ${familyBadgeClass(r.key)}`}>{r.family || '-'}</span></td>
                  <td>{r.input_used || '-'}</td>
                  <td>
                    {!hasVal ? (
                      <span className="note">{r.note || 'Unavailable'}</span>
                    ) : isCls ? (
                      <><b>{r.label || (r.value >= 0.5 ? 'Metal' : 'Non-metal')}</b><br /><small className="note">{fmt(r.value * 100, 1)}% P(metal)</small></>
                    ) : (
                      <b>{fmt(r.value)} {res.unit}</b>
                    )}
                  </td>
                  {knownVal !== null && knownVal !== undefined && (
                    <td className="mono">{hasVal ? `${r.value - knownVal >= 0 ? '+' : ''}${fmt(r.value - knownVal)}` : '-'}</td>
                  )}
                  {isCls ? (
                    <><td>{fmt(r.stats?.roc_auc)}</td><td>{fmt(r.stats?.accuracy)}</td></>
                  ) : (
                    <><td>{fmt(r.stats?.r2)}</td><td>{fmt(r.stats?.mad_mae, 2)}</td><td>{fmt(r.stats?.mae)}</td><td>{fmt(r.stats?.rmse)}</td></>
                  )}
                  <td className="mono">{compute}</td>
                  <td className="note">
                    {r.note || '-'}
                    {r.raw_reply && <><br /><small className="mono">Reply: {r.raw_reply}</small></>}
                  </td>
                </tr>
              )
            })}
            <tr className="ensemble-row">
              <td><b>Unified Ensemble</b></td>
              <td><span className="badge badge-green">Multimodal Gateway</span></td>
              <td>Weighted Aggregation</td>
              <td><b>{fmt(ensVal)} {res.unit}</b></td>
              {knownVal !== null && knownVal !== undefined && (
                <td className="mono">
                  {res.error_vs_known ? `${res.error_vs_known.signed_error >= 0 ? '+' : ''}${fmt(res.error_vs_known.signed_error)}` : '-'}
                </td>
              )}
              <td colSpan={isCls ? 4 : 6} className="note">
                {res.ensemble_prediction?.method} (&plusmn;{fmt(res.ensemble_prediction?.spread_std)})
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <div className="card card-amber" style={{ marginTop: 20 }}>
        <h3>LLM Prompt, Raw Output &amp; API Payload Inspector</h3>
        <div className="inspector-tabs">
          <button type="button" className={`inspector-btn ${inspectorTab === 'prop' ? 'on' : ''}`} onClick={() => setInspectorTab('prop')}>
            LLM-Prop Material Prompt
          </button>
          <button type="button" className={`inspector-btn ${inspectorTab === 'paper' ? 'on' : ''}`} onClick={() => setInspectorTab('paper')}>
            LLM4Mat-Bench Few-Shot Prompt
          </button>
          <button type="button" className={`inspector-btn ${inspectorTab === 'json' ? 'on' : ''}`} onClick={() => setInspectorTab('json')}>
            {rawReplies ? 'Raw LLM Replies & JSON' : 'Full JSON Payload'}
          </button>
          <button type="button" className="btn-secondary" style={{ marginLeft: 'auto' }} onClick={copyInspector}>
            {copied ? 'Copied!' : 'Copy Active Text'}
          </button>
        </div>
        <pre className="json-box">{activeText}</pre>
      </div>
    </div>
  )
}

export default function Predict({ properties, hasHfLlms, initialFormula = 'GaAs', initialProperty = 'band_gap' }) {
  const [mode, setMode] = useState('composition')
  const [formula, setFormula] = useState(initialFormula)
  const [property, setProperty] = useState(initialProperty)
  const [description, setDescription] = useState('')
  const [cifText, setCifText] = useState('')
  const [cifPreview, setCifPreview] = useState('')
  const [compText, setCompText] = useState('')
  const [compFilename, setCompFilename] = useState('')
  const [compPreview, setCompPreview] = useState('')
  const [includeLlms, setIncludeLlms] = useState(false)
  const [shots, setShots] = useState(5)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [batchFilter, setBatchFilter] = useState('')
  const [selectedBatchIdx, setSelectedBatchIdx] = useState(null)

  useEffect(() => {
    setFormula(initialFormula)
    setProperty(initialProperty)
  }, [initialFormula, initialProperty])

  async function handleCifUpload(file) {
    if (!file) return
    setError('')
    try {
      const text = await file.text()
      setCifText(text)
      setCompText('')
      const info = await readCif(text)
      setFormula(info.formula)
      setDescription(info.description)
      setCifPreview(`Parsed ${info.formula} (${info.crystal_system}, space group ${info.space_group}, ${info.sites} sites, a=${fmt(info.a, 2)} Å).`)
    } catch (e) {
      setError(e.message)
    }
  }

  async function handleCompUpload(file) {
    if (!file) return
    const text = await file.text()
    setCompText(text)
    setCompFilename(file.name)
    setCifText('')
    setCompPreview(`Loaded ${file.name} (${text.trim().split(/\r?\n/).length} lines).`)
  }

  async function runPrediction(override = null) {
    setLoading(true)
    setError('')
    setSelectedBatchIdx(null)
    try {
      const activeMode = override?.mode || mode
      const payload = {
        property: override?.property || property,
        include_hf_llms: includeLlms,
        shots,
      }
      if (activeMode === 'composition_file') {
        const text = override?.compText ?? compText
        if (!text.trim()) throw new Error('Please upload a composition file (.csv, .tsv, .txt, or .json).')
        payload.composition_file_content = text
        payload.filename = override?.compFilename ?? (compFilename || 'uploaded.csv')
      } else if (activeMode === 'cif') {
        const text = override?.cifText ?? cifText
        if (!text.trim()) throw new Error('Please upload a .cif file or load a sample CIF.')
        payload.cif_file_content = text
        const d = override?.description ?? description
        if (d.trim()) payload.description = d.trim()
      } else {
        const f = (override?.formula ?? formula).trim()
        if (!f) throw new Error('Please enter a chemical formula.')
        payload.formula = f
        const d = override?.description ?? description
        if (d.trim()) payload.description = d.trim()
      }

      const data = await predictPayload(payload)
      setResult(data)
      if (!data.items) saveLocalHistoryItem(data)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  async function loadSampleCif(name) {
    setMode('cif')
    setError('')
    try {
      const text = await fetchSampleText(name)
      setCifText(text)
      setCompText('')
      const info = await readCif(text)
      setFormula(info.formula)
      setDescription(info.description)
      setCifPreview(`Loaded ${name}: ${info.formula} (${info.crystal_system}, space group ${info.space_group}).`)
      await runPrediction({ mode: 'cif', cifText: text, description: info.description })
    } catch (e) {
      setError(e.message)
    }
  }

  async function loadSampleComp(name) {
    setMode('composition_file')
    setError('')
    try {
      const text = await fetchSampleText(name)
      setCompText(text)
      setCompFilename(name)
      setCifText('')
      setCompPreview(`Loaded sample ${name} (${text.trim().split(/\r?\n/).length} lines).`)
      await runPrediction({ mode: 'composition_file', compText: text, compFilename: name })
    } catch (e) {
      setError(e.message)
    }
  }

  const batchItems = result?.items
    ? result.items.filter((it) => `${it.material_id} ${it.formula}`.toLowerCase().includes(batchFilter.toLowerCase()))
    : []

  return (
    <>
      <div className="page-intro">
        <h1>Materials Property Prediction &amp; LLM Inspector</h1>
        <p>Predict band gap, formation energy, bulk modulus, and metallic character across LLM-Prop, CrabNet, and classical ML with full prompt and error breakdowns.</p>
      </div>

      <div className="pipeline-strip">
        <span className="step-pill"><b>1</b> Formula / CIF / Batch</span>
        <span className="step-pill"><b>2</b> Canonicalize &amp; Parse Lattice</span>
        <span className="step-pill"><b>3</b> Magpie · Attention · LLM Prompt</span>
        <span className="step-pill"><b>4</b> Multi-Model Inference</span>
        <span className="step-pill"><b>5</b> Weighted Ensemble &amp; Diagnostics</span>
      </div>

      <form className="card card-accent-top" onSubmit={(e) => { e.preventDefault(); runPrediction() }}>
        <div className="mode-tabs">
          <button type="button" className={`mode-btn ${mode === 'composition' ? 'on' : ''}`} onClick={() => setMode('composition')}>Chemical Formula</button>
          <button type="button" className={`mode-btn ${mode === 'cif' ? 'on' : ''}`} onClick={() => setMode('cif')}>CIF Structure (.cif)</button>
          <button type="button" className={`mode-btn ${mode === 'composition_file' ? 'on' : ''}`} onClick={() => setMode('composition_file')}>Batch File (.csv / .txt / .json)</button>
        </div>

        {mode === 'composition' && (
          <>
            <div className="form-grid">
              <label>
                Chemical Formula
                <input value={formula} onChange={(e) => setFormula(e.target.value)} placeholder="e.g. GaAs, Fe2O3, LiFePO4" maxLength={100} />
              </label>
              <label>
                Target Property
                <select value={property} onChange={(e) => setProperty(e.target.value)}>
                  {properties.map((p) => <option key={p.key} value={p.key}>{p.name} ({p.unit})</option>)}
                </select>
              </label>
              <div className="submit-cell">
                <button type="submit" className="primary" disabled={loading}>Run Prediction</button>
              </div>
            </div>
            <div className="quick-chips">
              <span>Quick examples:</span>
              {QUICK_FORMULAS.map((f) => (
                <button
                  key={f}
                  type="button"
                  className="chip-btn"
                  onClick={() => { setFormula(f); setDescription(''); runPrediction({ mode: 'composition', formula: f, description: '' }) }}
                >
                  {f}
                </button>
              ))}
            </div>
          </>
        )}

        {mode === 'cif' && (
          <div className="form-grid">
            <label>
              Upload CIF Structure File (.cif)
              <input type="file" accept=".cif" onChange={(e) => handleCifUpload(e.target.files[0])} />
            </label>
            <label>
              Target Property
              <select value={property} onChange={(e) => setProperty(e.target.value)}>
                {properties.map((p) => <option key={p.key} value={p.key}>{p.name} ({p.unit})</option>)}
              </select>
            </label>
            <div className="submit-cell">
              <button type="submit" className="primary" disabled={loading}>Parse CIF &amp; Predict</button>
            </div>
            {cifPreview && <div className="note" style={{ gridColumn: '1 / -1' }}>{cifPreview}</div>}
          </div>
        )}

        {mode === 'composition_file' && (
          <div className="form-grid">
            <label>
              Upload Composition Batch File (.csv, .tsv, .txt, .json)
              <input type="file" accept=".csv,.tsv,.txt,.json,.comp" onChange={(e) => handleCompUpload(e.target.files[0])} />
            </label>
            <label>
              Target Property
              <select value={property} onChange={(e) => setProperty(e.target.value)}>
                {properties.map((p) => <option key={p.key} value={p.key}>{p.name} ({p.unit})</option>)}
              </select>
            </label>
            <div className="submit-cell">
              <button type="submit" className="primary" disabled={loading}>Run File Benchmark</button>
            </div>
            {compPreview && <div className="note" style={{ gridColumn: '1 / -1' }}>{compPreview}</div>}
          </div>
        )}

        <div style={{ marginTop: 14 }}>
          <label>
            Crystal Text Description (optional — auto-generated when a CIF file is uploaded)
            <textarea value={description} onChange={(e) => setDescription(e.target.value)} placeholder="e.g. Cubic zincblende GaAs crystal structure..." />
          </label>
        </div>

        {hasHfLlms && (
          <div className="llm-options-box">
            <label className="check-row">
              <input type="checkbox" checked={includeLlms} onChange={(e) => setIncludeLlms(e.target.checked)} />
              <span>Include HuggingFace LLMs (Qwen2.5-0.5B-Instruct &amp; saved T5-small / LLM-Prop; slower on CPU)</span>
            </label>
            <div className="shots-wrap">
              <span>Few-shot context:</span>
              <select value={shots} onChange={(e) => setShots(Number(e.target.value))}>
                <option value={5}>5-shot (diverse quantiles)</option>
                <option value={0}>0-shot (zero-shot)</option>
              </select>
            </div>
          </div>
        )}

        <div className="sample-bar">
          <span>Load sample:</span>
          <button type="button" className="btn-secondary" onClick={() => loadSampleCif('sample_GaAs.cif')}>GaAs CIF</button>
          <button type="button" className="btn-secondary" onClick={() => loadSampleCif('sample_LiFePO4.cif')}>LiFePO4 CIF</button>
          <button type="button" className="btn-secondary" onClick={() => loadSampleCif('sample_SiO2.cif')}>SiO2 CIF</button>
          <button type="button" className="btn-secondary" onClick={() => loadSampleComp('sample_compositions.csv')}>Sample CSV</button>
          <button type="button" className="btn-secondary" onClick={() => loadSampleComp('sample_compositions.txt')}>Sample TXT</button>
        </div>
      </form>

      {loading && (
        <div className="loading-bar" role="status">
          <span className="spinner" />
          <span>Running inference across LLM-Prop, CrabNet, and classical ML models...</span>
        </div>
      )}

      {error && <p className="error">{error}</p>}

      {result && !result.items && <SingleResultView res={result} />}

      {result && result.items && (
        <div>
          <div className="result-hero">
            <div>
              <div className="hero-eyebrow">
                <span className="hero-pill">Batch File Benchmark</span>
                <span className="hero-pill">{result.source_file || 'Uploaded file'}</span>
                <span className="hero-pill">{result.property_name}</span>
              </div>
              <div className="hero-main-value">{result.count} Materials Evaluated</div>
              <div className="hero-sub">
                {result.batch_mae != null
                  ? `Batch Ensemble MAE vs file targets: ${fmt(result.batch_mae)} ${result.unit}`
                  : 'Click any row below to inspect full per-model and LLM prompt details.'}
              </div>
            </div>
          </div>

          <div className="card" style={{ padding: '12px 16px' }}>
            <input
              value={batchFilter}
              onChange={(e) => setBatchFilter(e.target.value)}
              placeholder="Filter formulas or IDs..."
              style={{ maxWidth: 280 }}
            />
          </div>

          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>ID</th><th>Formula</th><th>RF</th><th>XGBoost</th>
                  <th>{result.task === 'classification' ? 'SVC' : 'SVR'}</th>
                  <th>CatBoost</th><th>CrabNet</th><th>LLM-Prop</th>
                  <th>Ensemble ({result.unit})</th><th>Reference / Split</th>
                </tr>
              </thead>
              <tbody>
                {batchItems.map((it, idx) => {
                  const p = it.predictions || {}
                  return (
                    <tr
                      key={`${it.material_id}-${it.formula}-${idx}`}
                      className={selectedBatchIdx === idx ? 'active-row' : ''}
                      style={{ cursor: 'pointer' }}
                      onClick={() => setSelectedBatchIdx(idx)}
                    >
                      <td>{it.material_id || `#${idx + 1}`}</td>
                      <td><b>{it.formula}</b></td>
                      <td>{fmt(p.rf?.value)}</td>
                      <td>{fmt(p.xgb?.value)}</td>
                      <td>{fmt(p.svr?.value)}</td>
                      <td>{fmt(p.catboost?.value)}</td>
                      <td><b>{fmt(p.crabnet?.value)}</b></td>
                      <td>{fmt(p.textprop?.value)}</td>
                      <td><b>{fmt(it.ensemble_prediction?.final_value)}</b></td>
                      <td>
                        {it.file_target != null
                          ? `File: ${fmt(it.file_target)}`
                          : it.known
                            ? `${it.known.label || fmt(it.known.value)} (${it.known.split})`
                            : <span className="note">Not in subset</span>}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>

          {selectedBatchIdx !== null && batchItems[selectedBatchIdx] && (
            <div style={{ marginTop: 22 }}>
              <SingleResultView res={{ ...batchItems[selectedBatchIdx], source_mode: `Batch item (${batchItems[selectedBatchIdx].formula})` }} />
            </div>
          )}
        </div>
      )}
    </>
  )
}
