let DATA = null;
let currentMode = 'composition';
let currentCifText = '';
let currentCompText = '';
let currentCompName = '';
let compareProp = 'band_gap';

const apiInput = document.getElementById('api-url');
const savedApi = localStorage.getItem('matbench_api_url');
if (savedApi) apiInput.value = savedApi;
apiInput.addEventListener('change', () => localStorage.setItem('matbench_api_url', apiInput.value.trim()));

function fmt(v, d = 3) {
  return (v === null || v === undefined || Number.isNaN(Number(v))) ? '-' : Number(v).toFixed(d);
}

function getApiBase() {
  return (apiInput.value || '').trim().replace(/\/+$/, '');
}

// Navigation tabs
document.querySelectorAll('.nav-link').forEach(link => {
  link.addEventListener('click', (e) => {
    e.preventDefault();
    const tab = link.dataset.tab;
    document.querySelectorAll('.nav-link').forEach(a => a.classList.toggle('on', a.dataset.tab === tab));
    ['predict', 'compare', 'about'].forEach(t => {
      document.getElementById(`tab-${t}`).classList.toggle('hidden', t !== tab);
    });
  });
});

// Input mode tabs
function setMode(mode) {
  currentMode = mode;
  document.querySelectorAll('.mode-btn').forEach(b => b.classList.toggle('on', b.dataset.mode === mode));
  ['composition', 'cif', 'composition_file'].forEach(m => {
    document.getElementById(`pane-${m}`).classList.toggle('hidden', m !== mode);
  });
}
document.querySelectorAll('.mode-btn').forEach(b => b.addEventListener('click', () => setMode(b.dataset.mode)));

// Pure-JS CIF preview parser for offline/GitHub Pages mode
function parseCifClient(content) {
  const tags = {};
  const atomElements = {};
  const lines = content.split(/\r?\n/);
  let inLoop = false;
  let headers = [];
  let symIdx = -1;
  let multIdx = -1;
  for (const raw of lines) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    if (line.toLowerCase() === 'loop_') { inLoop = true; headers = []; symIdx = -1; multIdx = -1; continue; }
    if (line.startsWith('_')) {
      const parts = line.match(/'[^']*'|"[^"]*"|\S+/g) || [];
      if (inLoop && parts.length === 1) {
        const h = parts[0].toLowerCase();
        headers.push(h);
        if (h === '_atom_site_type_symbol') symIdx = headers.length - 1;
        if (h === '_atom_site_symmetry_multiplicity') multIdx = headers.length - 1;
      } else {
        inLoop = false;
        if (parts.length >= 2) tags[parts[0].toLowerCase()] = parts.slice(1).join(' ').replace(/^['"]|['"]$/g, '');
      }
      continue;
    }
    if (inLoop && headers.length) {
      const vals = line.match(/'[^']*'|"[^"]*"|\S+/g) || [];
      if (vals.length >= headers.length && symIdx >= 0) {
        const m = vals[symIdx].match(/^([A-Z][a-z]?)/);
        if (m) {
          const mult = multIdx >= 0 ? (parseFloat(vals[multIdx]) || 1) : 1;
          atomElements[m[1]] = (atomElements[m[1]] || 0) + mult;
        }
      }
    }
  }
  const fRaw = (tags['_chemical_formula_structural'] || tags['_chemical_formula_sum'] || '').replace(/\s+/g, '');
  const sg = tags['_symmetry_space_group_name_h-m'] || tags['_space_group_name_h-m_alt'] || 'P 1';
  const a = parseFloat((tags['_cell_length_a'] || '').replace(/\([^)]*\)/g, ''));
  const b = parseFloat((tags['_cell_length_b'] || '').replace(/\([^)]*\)/g, ''));
  const c = parseFloat((tags['_cell_length_c'] || '').replace(/\([^)]*\)/g, ''));
  const vol = parseFloat((tags['_cell_volume'] || '').replace(/\([^)]*\)/g, ''));
  const formula = fRaw || Object.entries(atomElements).map(([k, v]) => v === 1 ? k : `${k}${v}`).join('');
  const descr = `Crystal structure of ${formula} (space group ${sg})${!Number.isNaN(a) ? `, lattice a=${a.toFixed(2)} Å, b=${b.toFixed(2)} Å, c=${c.toFixed(2)} Å` : ''}${!Number.isNaN(vol) ? `, volume=${vol.toFixed(2)} Å³` : ''}.`;
  return { formula, space_group: sg, a, b, c, volume: vol, description: descr };
}

document.getElementById('cif-file-input').addEventListener('change', async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  currentCifText = await f.text();
  const parsed = parseCifClient(currentCifText);
  if (parsed.formula) document.getElementById('formula-input').value = parsed.formula;
  document.getElementById('description-input').value = parsed.description;
  const box = document.getElementById('cif-preview-box');
  box.classList.remove('hidden');
  box.innerHTML = `Parsed <b>${parsed.formula}</b> (space group ${parsed.space_group}). Click <b>Parse CIF &amp; Predict</b> to run models.`;
});

document.getElementById('comp-file-input').addEventListener('change', async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  currentCompText = await f.text();
  currentCompName = f.name;
  const box = document.getElementById('comp-preview-box');
  box.classList.remove('hidden');
  box.innerHTML = `Loaded <b>${f.name}</b> (${currentCompText.trim().split(/\r?\n/).length} lines).`;
});

window.loadSampleCif = async (name) => {
  setMode('cif');
  const text = await (await fetch(`samples/${name}`)).text();
  currentCifText = text;
  const parsed = parseCifClient(text);
  if (parsed.formula) document.getElementById('formula-input').value = parsed.formula;
  document.getElementById('description-input').value = parsed.description;
  const box = document.getElementById('cif-preview-box');
  box.classList.remove('hidden');
  box.innerHTML = `Loaded sample <b>${name}</b> (${parsed.formula}, space group ${parsed.space_group}).`;
  await runPrediction();
};

window.loadSampleComp = async (name) => {
  setMode('composition_file');
  currentCompText = await (await fetch(`samples/${name}`)).text();
  currentCompName = name;
  const box = document.getElementById('comp-preview-box');
  box.classList.remove('hidden');
  box.innerHTML = `Loaded sample <b>${name}</b>.`;
  await runPrediction();
};

window.runFormulaPreset = async (formula, propKey) => {
  setMode('composition');
  document.getElementById('formula-input').value = formula;
  currentCifText = '';
  currentCompText = '';
  document.getElementById('description-input').value = '';
  document.getElementById('prop-select').value = propKey;
  document.querySelectorAll('.prop-select-mirror').forEach(s => s.value = propKey);
  await runPrediction();
};

document.getElementById('check-api-btn').addEventListener('click', async () => {
  const st = document.getElementById('api-status');
  st.textContent = 'Checking...';
  try {
    const r = await fetch(`${getApiBase()}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ formula: 'SiO2', property: 'band_gap' }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    st.textContent = 'Connected (live inference active)';
    st.style.color = '#0f6b3a';
  } catch (err) {
    st.textContent = `Offline (${err.message}). Start python app.py locally or deploy Docker backend.`;
    st.style.color = '#9c1b1b';
  }
});

document.getElementById('predict-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  await runPrediction();
});

async function runPrediction() {
  const errBox = document.getElementById('error-box');
  const outBox = document.getElementById('predict-output');
  errBox.classList.add('hidden');
  outBox.innerHTML = '<p class="note">Running prediction...</p>';

  const prop = document.getElementById('prop-select').value;
  const formula = document.getElementById('formula-input').value.trim();
  const description = document.getElementById('description-input').value.trim();
  const payload = { property: prop };

  if (currentMode === 'composition_file' && currentCompText) {
    payload.composition_file_content = currentCompText;
    payload.filename = currentCompName;
  } else if (currentMode === 'cif' && currentCifText) {
    payload.cif_file_content = currentCifText;
    if (description) payload.description = description;
  } else {
    payload.formula = formula;
    if (description) payload.description = description;
  }

  try {
    const resp = await fetch(`${getApiBase()}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const res = await resp.json();
    if (!resp.ok) throw new Error(res.error || `HTTP ${resp.status}`);
    if (res.items) renderBatch(res);
    else renderSingle(res);
  } catch (err) {
    const parsedCif = (currentMode === 'cif' && currentCifText) ? parseCifClient(currentCifText) : null;
    outBox.innerHTML = `
      <div class="card card-teal">
        <h3>Client-Side Input Representation (Backend Offline)</h3>
        <p>Could not reach live inference backend at <code>${getApiBase()}</code> (${err.message}).</p>
        ${parsedCif ? `<p><b>Parsed CIF:</b> ${parsedCif.formula} · Space group ${parsedCif.space_group}<br><b>Generated Crystal Text:</b> ${parsedCif.description}</p>` : ''}
        ${currentCompText ? `<p><b>Parsed Composition File (${currentCompName}):</b></p><pre class="json-box">${currentCompText.slice(0, 800)}</pre>` : ''}
        <p class="note">To run live RF, XGBoost, SVR/SVC, CrabNet &amp; LLM-Prop predictions here, start <code>python app.py</code> locally (<code>http://127.0.0.1:5000</code>) or paste your Hugging Face Space URL above, and click <b>Check Backend Connection</b>.</p>
      </div>`;
  }
}

function renderSingle(res) {
  const isCls = res.task === 'classification';
  const rowsHtml = Object.entries(res.predictions).map(([k, r]) => `
    <tr class="${k === 'crabnet' ? 'highlight-row' : ''}">
      <td><b>${r.model}</b></td>
      <td><b>${fmt(r.value)}</b></td>
      <td>${isCls ? fmt(r.roc_auc) : fmt(r.r2)}</td>
      <td>${isCls ? fmt(r.accuracy) : fmt(r.mad_mae, 2)}</td>
      <td class="note">${r.note || '-'}</td>
    </tr>`).join('');

  const predBars = Object.values(res.predictions)
    .filter(r => r.value !== null && r.value !== undefined)
    .map(r => [r.model, Number(r.value), '#1b3b63']);
  if (res.ensemble_prediction.final_value !== null) predBars.push(['Unified Ensemble', Number(res.ensemble_prediction.final_value), '#0d7490']);
  if (res.known) predBars.push(['DFT Reference', Number(res.known.value), '#15803d']);
  const maxAbs = Math.max(...predBars.map(x => Math.abs(x[1])), 1e-6);
  const predBarsHtml = predBars.map(([lbl, v, col]) => `
    <div class="row"><span>${lbl}</span><div><i style="width:${Math.min(100, 100 * Math.abs(v) / maxAbs).toFixed(1)}%;background:${col};"></i></div><b>${fmt(v)}</b></div>`).join('');

  const colors = ['#1b3b63', '#0d7490', '#b45309', '#15803d', '#6d28d9', '#be123c'];
  const stoichHtml = (res.composition_breakdown || []).map((c, idx) =>
    `<div class="stoich-seg" style="width:${(c.fraction * 100).toFixed(1)}%;background:${colors[idx % colors.length]};">${c.element} ${(c.fraction * 100).toFixed(0)}%</div>`
  ).join('');
  const metricKey = isCls ? 'roc_auc' : 'r2';
  const qRaw = Object.values(res.predictions).filter(r => r[metricKey] !== null && r[metricKey] !== undefined);
  const qTop = Math.max(...qRaw.map(r => Math.max(0, r[metricKey])), 1e-6);
  const qBarsHtml = qRaw.map(r => `
    <div class="row"><span>${r.model}</span><div><i style="width:${Math.min(100, 100 * Math.max(0, r[metricKey]) / qTop).toFixed(1)}%;background:#0d7490;"></i></div><b>${fmt(r[metricKey])}</b></div>`).join('');

  document.getElementById('predict-output').innerHTML = `
    <div class="banner">
      <div>
        <div class="sub">${res.property_name} (${res.task})</div>
        <div class="big-val">${res.formula} → ${fmt(res.ensemble_prediction.final_value)} ${res.unit} ${res.ensemble_prediction.label ? '· ' + res.ensemble_prediction.label : ''}</div>
        <div class="sub">${res.ensemble_prediction.method} (±${fmt(res.ensemble_prediction.spread_std)})</div>
      </div>
      ${res.known ? `<div style="text-align:right;"><div class="sub">DFT Reference</div><div class="big-val" style="font-size:22px;">${res.known.label || fmt(res.known.value) + ' ' + res.unit}</div><div class="sub">Split: <b>${res.known.split}</b>${res.known.ensemble_abs_error !== null && res.known.ensemble_abs_error !== undefined ? ` · |Δ| = <b>${fmt(res.known.ensemble_abs_error)} ${res.unit}</b>` : ''}</div></div>` : ''}
    </div>
    ${res.generated_description_from_cif ? `<div class="card card-teal"><b>Crystal Text Generated from CIF:</b> ${res.generated_description_from_cif}</div>` : ''}
    <div class="scroll"><table>
      <thead><tr><th>Model</th><th>Prediction (${res.unit})</th><th>${isCls ? 'ROC AUC' : 'R²'}</th><th>${isCls ? 'Accuracy' : 'MAD:MAE'}</th><th>Details / Raw LLM reply</th></tr></thead>
      <tbody>${rowsHtml}</tbody>
    </table></div>
    <div class="charts">
      <div class="card card-blue"><h3>Prediction Graph (${res.property_name} · ${res.unit})</h3>${predBarsHtml}</div>
      <div class="card card-teal"><h3>Stoichiometry &amp; Test Reliability</h3><div class="stoich-bar">${stoichHtml}</div>${qBarsHtml}</div>
    </div>`;
}

function renderBatch(res) {
  const rowsHtml = res.items.map(it => `
    <tr>
      <td>${it.material_id}</td><td><b>${it.formula}</b></td>
      <td>${fmt(it.predictions.rf?.value)}</td><td>${fmt(it.predictions.xgb?.value)}</td>
      <td>${fmt(it.predictions.svr?.value)}</td><td><b>${fmt(it.predictions.crabnet?.value)}</b></td>
      <td>${fmt(it.predictions.textprop?.value)}</td>
      <td><b>${fmt(it.ensemble_prediction.final_value)}</b></td>
    </tr>`).join('');
  const vals = res.items.map(it => [`${it.material_id} (${it.formula})`, Number(it.ensemble_prediction.final_value)]);
  const top = Math.max(...vals.map(v => Math.abs(v[1])), 1e-6);
  const barsHtml = vals.map(([lbl, v]) => `
    <div class="row"><span><b>${lbl}</b></span><div><i style="width:${Math.min(100, 100 * Math.abs(v) / top).toFixed(1)}%;background:#0d7490;"></i></div><b>${fmt(v)}</b></div>`).join('');
  document.getElementById('predict-output').innerHTML = `
    <div class="banner"><div><div class="sub">Batch Composition File Benchmark</div><div class="big-val">${res.count} Materials Evaluated (${res.property_name})</div></div></div>
    <div class="scroll"><table>
      <thead><tr><th>ID</th><th>Formula</th><th>RF</th><th>XGB</th><th>${res.task === 'classification' ? 'SVC' : 'SVR'}</th><th>CrabNet</th><th>LLM-Prop</th><th>Ensemble (${res.unit})</th></tr></thead>
      <tbody>${rowsHtml}</tbody>
    </table></div>
    <div class="card card-blue" style="margin-top:16px;"><h3>Batch Ensemble Predictions Graph (${res.property_name} · ${res.unit})</h3>${barsHtml}</div>`;
}

window.downloadCompareCsv = () => {
  const entry = DATA.results.properties[compareProp];
  const labels = DATA.model_labels[compareProp];
  const lines = ['property,model,mae,rmse,r2,mad_mae,roc_auc,accuracy,train_s,infer_s_per_1000,ram_mb,size_mb'];
  for (const [k, m] of Object.entries(entry.models)) {
    lines.push([compareProp, `"${labels[k] || k}"`, m.mae ?? '', m.rmse ?? '', m.r2 ?? '', m.mad_mae ?? '', m.roc_auc ?? '', m.accuracy ?? '', m.train_s ?? '', m.infer_s_per_1000 ?? '', m.ram_mb ?? '', m.size_mb ?? ''].join(','));
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/csv' }));
  a.download = `${compareProp}_benchmark_results.csv`;
  a.click();
};

window.downloadCompareJson = () => {
  const payload = { property: compareProp, benchmark: DATA.results.properties[compareProp], llm_evaluations: DATA.llm_results[compareProp] || [] };
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }));
  a.download = `${compareProp}_benchmark_results.json`;
  a.click();
};

function renderCompare(prop) {
  compareProp = prop;
  const info = DATA.properties[prop];
  const isCls = info.task === 'classification';
  const entry = DATA.results.properties[prop];
  const labels = DATA.model_labels[prop];

  document.querySelectorAll('#compare-tabs a').forEach(a => a.classList.toggle('on', a.dataset.prop === prop));
  const dlLink = document.getElementById('dl-train-1000');
  if (dlLink) dlLink.href = `https://raw.githubusercontent.com/Manidweep27/Benchmarking-Large-Language-Models-for-Materials-Property-Prediction/main/matbench-webapp-final/data/${prop}.csv`;
  document.getElementById('compare-summary').textContent = `${entry.n} compositions: ${entry.n_train} training (80%), ${entry.n_test} testing (10%). Measured on: ${DATA.results.machine}.`;

  const tbl = document.getElementById('compare-local-table');
  const cols = isCls ? '<th>ROC AUC</th><th>Accuracy</th>' : '<th>MAE</th><th>RMSE</th><th>R²</th><th>MAD:MAE</th>';
  const rows = Object.entries(entry.models).map(([k, m]) => `
    <tr class="${(k === 'crabnet' || k === 'textprop') ? 'highlight-row' : ''}">
      <td><b>${labels[k] || k}</b></td>
      <td>${DATA.model_meta[k]?.family || '-'}</td>
      <td>${DATA.model_meta[k]?.input || '-'}</td>
      ${isCls ? `<td><b>${fmt(m.roc_auc)}</b></td><td>${fmt(m.accuracy)}</td>` : `<td>${fmt(m.mae)}</td><td>${fmt(m.rmse)}</td><td>${fmt(m.r2)}</td><td><b>${fmt(m.mad_mae, 2)}</b></td>`}
      <td>${fmt(m.train_s, 1)}</td><td>${fmt(m.infer_s_per_1000, 3)}</td><td>${fmt(m.size_mb, 2)}</td>
    </tr>`).join('');
  tbl.innerHTML = `<thead><tr><th>Model</th><th>Family</th><th>Representation</th>${cols}<th>Train (s)</th><th>Predict (s/1000)</th><th>Size (MB)</th></tr></thead><tbody>${rows}</tbody>`;

  const chartSpecs = isCls
    ? [['Accuracy: ROC AUC (higher is better)', 'roc_auc'], ['Accuracy: Classification Accuracy', 'accuracy'], ['Training time (s)', 'train_s'], ['Model size (MB)', 'size_mb']]
    : [['Accuracy: MAD:MAE (higher is better)', 'mad_mae'], ['Accuracy: R² (higher is better)', 'r2'], ['Training time (s)', 'train_s'], ['Model size (MB)', 'size_mb']];
  document.getElementById('compare-charts').innerHTML = chartSpecs.map(([title, field]) => {
    const top = Math.max(...Object.values(entry.models).map(m => Math.max(0, m[field] || 0)), 1e-6);
    const bars = Object.entries(entry.models).map(([k, m]) => {
      const val = m[field] || 0;
      return `<div class="row"><span>${labels[k] || k}</span><div><i style="width:${(100 * Math.max(0, val) / top).toFixed(1)}%"></i></div><b>${fmt(val, 2)}</b></div>`;
    }).join('');
    return `<div class="card chart"><h3>${title}</h3>${bars}</div>`;
  }).join('');

  const llmRows = (DATA.llm_results[prop] || []).map(r => `
    <tr>
      <td><b>${r.model}</b></td><td>${r.method}</td>
      ${isCls ? `<td>${fmt(r.roc_auc)}</td><td>${fmt(r.accuracy)}</td>` : `<td>${fmt(r.mae)}</td><td>${fmt(r.r2)}</td><td><b>${fmt(r.mad_mae, 2)}</b></td>`}
      <td>${fmt(r.train_s, 0)}</td><td>${fmt(r.size_mb, 1)}</td><td>${r.hardware}</td>
    </tr>`).join('');
  document.getElementById('compare-llm-table').innerHTML = llmRows
    ? `<thead><tr><th>Model</th><th>Method</th>${isCls ? '<th>ROC AUC</th><th>Accuracy</th>' : '<th>MAE</th><th>R²</th><th>MAD:MAE</th>'}<th>Train (s)</th><th>Size (MB)</th><th>Hardware</th></tr></thead><tbody>${llmRows}</tbody>`
    : '<tbody><tr><td class="note">No GPU LLM evaluation JSONs for this property yet.</td></tr></tbody>';

  const paperRows = (DATA.paper_benchmarks[prop] || []).map(r => `
    <tr><td><span class="badge">${r.modality}</span></td><td><b>${r.model}</b></td>${isCls ? `<td><b>${fmt(r.roc_auc)}</b></td>` : `<td><b>${fmt(r.mad_mae)}</b></td><td>${fmt(r.mae)}</td>`}<td class="note">${r.note}</td></tr>`).join('');
  document.getElementById('compare-paper-table').innerHTML = `<thead><tr><th>Modality</th><th>Model</th>${isCls ? '<th>ROC AUC</th>' : '<th>MAD:MAE</th><th>MAE</th>'}<th>Source</th></tr></thead><tbody>${paperRows}</tbody>`;
}

(async function init() {
  DATA = await (await fetch('data/benchmarks.json')).json();
  const optionsHtml = Object.entries(DATA.properties).map(([k, p]) => `<option value="${k}">${p.name} (${p.unit})</option>`).join('');
  const mainSel = document.getElementById('prop-select');
  mainSel.innerHTML = optionsHtml;
  document.querySelectorAll('.prop-select-mirror').forEach(s => {
    s.innerHTML = optionsHtml;
    s.addEventListener('change', () => {
      mainSel.value = s.value;
      document.querySelectorAll('.prop-select-mirror').forEach(x => x.value = s.value);
    });
  });
  mainSel.addEventListener('change', () => {
    document.querySelectorAll('.prop-select-mirror').forEach(x => x.value = mainSel.value);
  });

  document.getElementById('compare-tabs').innerHTML = Object.entries(DATA.properties)
    .map(([k, p]) => `<a href="#compare" data-prop="${k}">${p.name}</a>`).join('');
  document.querySelectorAll('#compare-tabs a').forEach(a => a.addEventListener('click', (e) => {
    e.preventDefault();
    renderCompare(a.dataset.prop);
  }));
  renderCompare('band_gap');
})();
