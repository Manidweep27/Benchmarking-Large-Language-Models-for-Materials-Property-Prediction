(() => {
  const form = document.getElementById('predict-form');
  if (!form) return;

  const modeInput = document.getElementById('input_mode');
  const modeBtns = document.querySelectorAll('.mode-btn');
  const panes = {
    composition: document.getElementById('pane-composition'),
    cif: document.getElementById('pane-cif'),
    composition_file: document.getElementById('pane-composition_file'),
  };

  const formulaInput = document.getElementById('formula-input');
  const descInput = document.getElementById('description-input');
  const mainProp = document.getElementById('prop-select');
  const mirrorProps = document.querySelectorAll('.prop-select-mirror');
  const cifContentInput = document.getElementById('cif_content');
  const compContentInput = document.getElementById('composition_content');
  const compFilenameInput = document.getElementById('composition_filename');
  const llmCheckbox = document.getElementById('llm');
  const shotsSelect = document.getElementById('shots-select');

  const loadingBanner = document.getElementById('loading-banner');
  const loadingText = document.getElementById('loading-text');
  const errorBanner = document.getElementById('error-banner');
  const resultsContainer = document.getElementById('results-container');

  const STOICH_COLORS = ['#16325b', '#0f766e', '#d97706', '#2563eb', '#7c3aed', '#be123c', '#059669'];
  let lastBatchData = null;

  function esc(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function fmt(val, digits = 3) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return '-';
    return Number(val).toFixed(digits);
  }

  function setMode(mode) {
    modeInput.value = mode;
    modeBtns.forEach((b) => b.classList.toggle('on', b.dataset.mode === mode));
    Object.entries(panes).forEach(([k, el]) => {
      if (el) el.classList.toggle('hidden', k !== mode);
    });
  }

  modeBtns.forEach((btn) => btn.addEventListener('click', () => setMode(btn.dataset.mode)));

  mirrorProps.forEach((sel) => {
    sel.addEventListener('change', () => {
      mainProp.value = sel.value;
      mirrorProps.forEach((s) => { s.value = sel.value; });
    });
  });
  mainProp.addEventListener('change', () => {
    mirrorProps.forEach((s) => { s.value = mainProp.value; });
  });

  // Quick example formula chips
  document.querySelectorAll('.chip-btn[data-formula]').forEach((chip) => {
    chip.addEventListener('click', () => {
      setMode('composition');
      formulaInput.value = chip.dataset.formula;
      cifContentInput.value = '';
      compContentInput.value = '';
      descInput.value = '';
      submitAjaxPrediction();
    });
  });

  // CIF upload & drag-drop
  const cifFileInput = document.getElementById('cif-file-input');
  const compFileInput = document.getElementById('comp-file-input');

  async function handleCifFile(file) {
    if (!file) return;
    const text = await file.text();
    cifContentInput.value = text;
    compContentInput.value = '';
    await previewCifText(text, file.name);
  }

  async function handleCompFile(file) {
    if (!file) return;
    const text = await file.text();
    compContentInput.value = text;
    compFilenameInput.value = file.name;
    cifContentInput.value = '';
    const box = document.getElementById('comp-preview-box');
    box.classList.remove('hidden');
    const lines = text.trim().split(/\r?\n/);
    box.innerHTML = `Loaded <b>${esc(file.name)}</b> (${lines.length} lines): <code>${esc(lines.slice(0, 3).join(' | '))}</code>`;
  }

  cifFileInput?.addEventListener('change', (e) => handleCifFile(e.target.files[0]));
  compFileInput?.addEventListener('change', (e) => handleCompFile(e.target.files[0]));

  function wireDropZone(zoneId, onFile) {
    const zone = document.getElementById(zoneId);
    if (!zone) return;
    ['dragenter', 'dragover'].forEach((ev) => {
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        zone.classList.add('drag-over');
      });
    });
    ['dragleave', 'drop'].forEach((ev) => {
      zone.addEventListener(ev, (e) => {
        e.preventDefault();
        zone.classList.remove('drag-over');
      });
    });
    zone.addEventListener('drop', (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) onFile(f);
    });
  }
  wireDropZone('cif-drop-zone', handleCifFile);
  wireDropZone('comp-drop-zone', handleCompFile);

  async function previewCifText(text, name) {
    const box = document.getElementById('cif-preview-box');
    box.classList.remove('hidden');
    box.textContent = `Parsing ${name}...`;
    try {
      const resp = await fetch('/api/cif', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content: text }),
      });
      const info = await resp.json();
      if (!resp.ok) throw new Error(info.error || 'Failed to parse CIF');
      formulaInput.value = info.formula;
      descInput.value = info.description;
      box.innerHTML = `Parsed <b>${esc(info.formula)}</b> (${esc(info.crystal_system)}, space group ${esc(info.space_group)}, ${esc(info.sites)} sites, a=${fmt(info.a, 2)} Å). Ready to predict.`;
    } catch (err) {
      box.textContent = err.message;
    }
  }

  window.loadSampleCif = async (filename) => {
    setMode('cif');
    const resp = await fetch(`/samples/${filename}`);
    const text = await resp.text();
    cifContentInput.value = text;
    compContentInput.value = '';
    await previewCifText(text, filename);
    await submitAjaxPrediction(`CIF structure (${filename})`);
  };

  window.loadSampleComp = async (filename) => {
    setMode('composition_file');
    const resp = await fetch(`/samples/${filename}`);
    const text = await resp.text();
    compContentInput.value = text;
    compFilenameInput.value = filename;
    cifContentInput.value = '';
    descInput.value = '';
    const box = document.getElementById('comp-preview-box');
    box.classList.remove('hidden');
    box.innerHTML = `Loaded sample <b>${esc(filename)}</b> (${text.trim().split(/\r?\n/).length} lines).`;
    await submitAjaxPrediction();
  };

  function setLoading(active, msg) {
    loadingBanner.classList.toggle('hidden', !active);
    if (msg) loadingText.textContent = msg;
    form.querySelectorAll('button[type="submit"]').forEach((b) => { b.disabled = active; });
  }

  function showError(msg) {
    if (!msg) {
      errorBanner.classList.add('hidden');
      errorBanner.textContent = '';
    } else {
      errorBanner.classList.remove('hidden');
      errorBanner.textContent = msg;
    }
  }

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    submitAjaxPrediction();
  });

  async function submitAjaxPrediction(customSourceLabel = '') {
    showError('');
    const mode = modeInput.value || 'composition';
    const prop = mainProp.value || 'band_gap';
    const includeHf = Boolean(llmCheckbox?.checked);
    const shots = Number(shotsSelect?.value ?? 5);
    const desc = descInput.value.trim();

    const payload = {
      property: prop,
      include_hf_llms: includeHf,
      shots,
    };

    if (mode === 'composition_file') {
      if (!compContentInput.value.trim()) {
        showError('Please upload a composition file (.csv, .tsv, .txt, or .json) or choose a sample file.');
        return;
      }
      payload.composition_file_content = compContentInput.value;
      payload.filename = compFilenameInput.value || 'uploaded_file.csv';
    } else if (mode === 'cif') {
      if (!cifContentInput.value.trim()) {
        showError('Please upload a .cif file or choose a sample CIF.');
        return;
      }
      payload.cif_file_content = cifContentInput.value;
      if (desc) payload.description = desc;
    } else {
      const f = formulaInput.value.trim();
      if (!f) {
        showError('Please enter a chemical formula (e.g. GaAs, Fe2O3, LiFePO4).');
        return;
      }
      payload.formula = f;
      if (desc) payload.description = desc;
    }

    setLoading(
      true,
      includeHf
        ? 'Running ML, CrabNet, LLM-Prop & HuggingFace LLM inference (may take a moment on CPU)...'
        : 'Running inference across LLM-Prop, CrabNet, and classical ML models...'
    );

    try {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok || data.status === 'failed') {
        throw new Error(data.error || `Prediction failed (HTTP ${resp.status})`);
      }
      if (customSourceLabel && !data.items) {
        data.source_mode = customSourceLabel;
      }
      if (data.items) {
        lastBatchData = data;
        renderBatchResults(data);
      } else {
        renderSingleResults(data);
      }
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function familyBadgeClass(key) {
    if (key === 'textprop' || key === 'llmprop_hf' || key === 't5_hf' || key === 'qwen_fewshot') return 'badge-teal';
    if (key === 'crabnet') return 'badge-gold';
    return 'badge-slate';
  }

  function barColorClass(key) {
    if (key === 'textprop' || key === 'llmprop_hf' || key === 't5_hf' || key === 'qwen_fewshot') return 'is-llm';
    if (key === 'crabnet') return 'is-crabnet';
    return '';
  }

  function buildSingleModelDetailHtml(res) {
    const isCls = res.task === 'classification';
    const rows = res.rows || [];
    const activeRows = rows.filter((r) => r.value !== null && r.value !== undefined);
    const ensVal = res.ensemble_prediction?.final_value;
    const knownVal = res.known ? res.known.value : (res.file_target !== undefined && res.file_target !== null ? res.file_target : null);

    // Best single model (by test metric)
    let bestModelName = '-';
    if (activeRows.length) {
      const scored = activeRows.filter((r) => r.stats);
      if (scored.length) {
        scored.sort((a, b) => isCls
          ? ((b.stats.roc_auc ?? 0) - (a.stats.roc_auc ?? 0))
          : ((a.stats.mae ?? 999) - (b.stats.mae ?? 999)));
        bestModelName = scored[0].model;
      } else {
        bestModelName = activeRows[0].model;
      }
    }

    // Visual comparison chart bounds
    const chartValues = activeRows.map((r) => Number(r.value));
    if (ensVal !== null && ensVal !== undefined) chartValues.push(Number(ensVal));
    if (knownVal !== null && knownVal !== undefined) chartValues.push(Number(knownVal));
    const minVal = isCls ? 0 : Math.min(0, ...chartValues);
    const maxVal = isCls ? 1 : Math.max(1e-6, ...chartValues);
    const span = Math.max(1e-6, maxVal - minVal);
    const pct = (v) => Math.max(0, Math.min(100, ((Number(v) - minVal) / span) * 100));

    const refMarkerHtml = knownVal !== null && knownVal !== undefined
      ? `<div class="ref-marker" style="left:${pct(knownVal).toFixed(2)}%" title="DFT Reference: ${fmt(knownVal)} ${esc(res.unit)}"></div>`
      : '';

    const barsHtml = [
      ...activeRows.map((r) => `
        <div class="pred-bar-row">
          <div class="pred-bar-label" title="${esc(r.model)}">${esc(r.model)}</div>
          <div class="pred-bar-track">
            <div class="pred-bar-fill ${barColorClass(r.key)}" style="width:${pct(r.value).toFixed(2)}%"></div>
            ${refMarkerHtml}
          </div>
          <div class="pred-bar-val">${fmt(r.value)} ${esc(res.unit)}</div>
        </div>
      `),
      ensVal !== null && ensVal !== undefined ? `
        <div class="pred-bar-row">
          <div class="pred-bar-label"><b>Unified Ensemble</b></div>
          <div class="pred-bar-track">
            <div class="pred-bar-fill is-ensemble" style="width:${pct(ensVal).toFixed(2)}%"></div>
            ${refMarkerHtml}
          </div>
          <div class="pred-bar-val">${fmt(ensVal)} ${esc(res.unit)}</div>
        </div>
      ` : '',
    ].join('');

    // Stoichiometry bar
    const breakdown = res.composition_breakdown || [];
    const stoichSegs = breakdown.map((el, idx) =>
      `<div class="stoich-seg" style="width:${(el.fraction * 100).toFixed(2)}%;background:${STOICH_COLORS[idx % STOICH_COLORS.length]}" title="${esc(el.element)}: ${(el.fraction * 100).toFixed(1)}%"></div>`
    ).join('');
    const stoichPills = breakdown.map((el, idx) =>
      `<span class="badge" style="background:${STOICH_COLORS[idx % STOICH_COLORS.length]}15;color:${STOICH_COLORS[idx % STOICH_COLORS.length]}">${esc(el.element)}: ${fmt(el.fraction * 100, 1)}% (${el.count})</span>`
    ).join('');

    const cif = res.cif_metadata;
    const cifGridHtml = cif ? `
      <div class="meta-grid">
        <div class="meta-box"><small>Crystal System</small><strong>${esc(cif.crystal_system || '-')}</strong></div>
        <div class="meta-box"><small>Space Group</small><strong>${esc(cif.space_group || '-')}${cif.space_group_number ? ` (#${esc(cif.space_group_number)})` : ''}</strong></div>
        <div class="meta-box"><small>Lattice (a, b, c Å)</small><strong>${fmt(cif.a, 2)}, ${fmt(cif.b, 2)}, ${fmt(cif.c, 2)}</strong></div>
        <div class="meta-box"><small>Angles (α, β, γ°)</small><strong>${fmt(cif.alpha, 1)}, ${fmt(cif.beta, 1)}, ${fmt(cif.gamma, 1)}</strong></div>
        <div class="meta-box"><small>Volume / Density</small><strong>${cif.volume ? `${fmt(cif.volume, 2)} Å³` : '-'}${cif.density ? ` · ${fmt(cif.density, 2)} g/cm³` : ''}</strong></div>
        <div class="meta-box"><small>Atomic Sites</small><strong>${esc(cif.sites ?? '-')}</strong></div>
      </div>
    ` : '';

    const descr = res.inputs_received?.description;
    const descrHtml = descr ? `
      <div class="descr-callout">
        <b>Crystal Text Description${res.generated_description_from_cif ? ' (Auto-generated from CIF)' : ''}:</b>
        ${esc(descr)}
      </div>
    ` : '';

    // Table rows
    const tableRowsHtml = rows.map((r) => {
      const hasVal = r.value !== null && r.value !== undefined;
      const errCell = knownVal !== null && knownVal !== undefined
        ? `<td class="mono">${hasVal ? `${(r.value - knownVal >= 0 ? '+' : '')}${fmt(r.value - knownVal)}` : '-'}</td>`
        : '';
      const predCell = !hasVal
        ? `<span class="note">${esc(r.note || 'Unavailable')}</span>`
        : isCls
          ? `<b>${esc(r.label || (r.value >= 0.5 ? 'Metal' : 'Non-metal'))}</b><br><small class="note">${fmt(r.value * 100, 1)}% P(metal)</small>`
          : `<b>${fmt(r.value)} ${esc(res.unit)}</b>`;

      const metricsCells = isCls
        ? `<td>${fmt(r.stats?.roc_auc)}</td><td>${fmt(r.stats?.accuracy)}</td>`
        : `<td>${fmt(r.stats?.r2)}</td><td>${fmt(r.stats?.mad_mae, 2)}</td><td>${fmt(r.stats?.mae)}</td><td>${fmt(r.stats?.rmse)}</td>`;

      const computeText = [
        r.stats?.size_mb !== undefined && r.stats?.size_mb !== null ? `${fmt(r.stats.size_mb, 2)} MB` : null,
        r.stats?.infer_s_per_1000 !== undefined && r.stats?.infer_s_per_1000 !== null ? `${fmt(r.stats.infer_s_per_1000, 3)} s/1k` : null,
        r.stats?.params_m ? `${fmt(r.stats.params_m, 2)}M params` : null,
      ].filter(Boolean).join(' · ') || '-';

      return `
        <tr class="${['textprop', 'crabnet', 'qwen_fewshot', 't5_hf', 'llmprop_hf'].includes(r.key) ? 'highlight-row' : ''}">
          <td><b>${esc(r.model)}</b></td>
          <td><span class="badge ${familyBadgeClass(r.key)}">${esc(r.family || '-')}</span></td>
          <td>${esc(r.input_used || '-')}</td>
          <td>${predCell}</td>
          ${errCell}
          ${metricsCells}
          <td class="mono">${computeText}</td>
          <td class="note">
            ${esc(r.note || '-')}
            ${r.raw_reply ? `<br><small class="mono">Reply: ${esc(r.raw_reply)}</small>` : ''}
          </td>
        </tr>
      `;
    }).join('');

    const rawReplies = rows
      .filter((r) => r.raw_reply)
      .map((r) => `${r.model}:\n${r.raw_reply}`)
      .join('\n\n');

    const jsonPretty = JSON.stringify(res, null, 2);

    return `
      <div class="result-hero">
        <div>
          <div class="hero-eyebrow">
            <span class="hero-pill">${esc(res.source_mode || res.inputs_received?.modality || 'Composition')}</span>
            <span class="hero-pill">${esc(res.property_name)}</span>
            <span class="hero-pill">${esc(res.task)}</span>
          </div>
          <div class="hero-main-value">
            ${esc(res.formula)} → ${fmt(ensVal)} ${esc(res.unit)}${res.ensemble_prediction?.label ? ` · ${esc(res.ensemble_prediction.label)}` : ''}
          </div>
          <div class="hero-sub">
            ${esc(res.ensemble_prediction?.method)} · Inter-model spread: ±${fmt(res.ensemble_prediction?.spread_std)} ${esc(res.unit)}
          </div>
        </div>
        ${res.known ? `
          <div class="hero-ref-box">
            <div class="ref-title">DFT Reference (${esc(res.known.split)} split)</div>
            <div class="ref-val">${res.known.label ? `${esc(res.known.label)} (${fmt(res.known.value)})` : `${fmt(res.known.value)} ${esc(res.unit)}`}</div>
            ${res.error_vs_known ? `
              <div class="hero-ref-metrics">
                <span>|Error|: ${fmt(res.error_vs_known.abs_error)} ${esc(res.unit)}</span>
                <span>Signed: ${res.error_vs_known.signed_error >= 0 ? '+' : ''}${fmt(res.error_vs_known.signed_error)}</span>
                ${res.error_vs_known.pct_error !== null ? `<span>Rel: ${fmt(res.error_vs_known.pct_error, 1)}%</span>` : ''}
              </div>
            ` : ''}
          </div>
        ` : (res.file_target !== undefined && res.file_target !== null ? `
          <div class="hero-ref-box">
            <div class="ref-title">Uploaded File Target</div>
            <div class="ref-val">${fmt(res.file_target)} ${esc(res.unit)}</div>
          </div>
        ` : `
          <div class="hero-ref-box">
            <div class="ref-title">Out-of-Subset Material</div>
            <div class="ref-val" style="font-size:16px;">Novel / Unlisted Composition</div>
            <div class="hero-ref-metrics"><span>Not present in 10k benchmark split</span></div>
          </div>
        `)}
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <small>Ensemble Prediction</small>
          <strong>${fmt(ensVal)} ${esc(res.unit)}</strong>
          <span>${activeRows.length} active models aggregated</span>
        </div>
        <div class="kpi-card">
          <small>Inter-Model Spread (σ)</small>
          <strong>±${fmt(res.ensemble_prediction?.spread_std)}</strong>
          <span>Agreement across ML, GNN &amp; LLM</span>
        </div>
        <div class="kpi-card">
          <small>Top Evaluated Model</small>
          <strong style="font-size:17px;">${esc(bestModelName)}</strong>
          <span>Ranked by held-out test ${isCls ? 'ROC AUC' : 'MAE'}</span>
        </div>
        <div class="kpi-card">
          <small>Active Modality</small>
          <strong style="font-size:17px; text-transform:capitalize;">${esc(res.inputs_received?.modality || 'composition')}</strong>
          <span>Canonical: ${esc(res.canonical_formula)}</span>
        </div>
      </div>

      <div class="card card-teal">
        <h3>Material, Stoichiometry &amp; Crystal Structure</h3>
        <div class="stoich-bar">${stoichSegs}</div>
        <div class="pills">
          <span class="badge">Formula: ${esc(res.formula)}</span>
          <span class="badge badge-slate">Canonical: ${esc(res.canonical_formula)}</span>
          ${res.molar_mass ? `<span class="badge badge-slate">Molar Mass: ${fmt(res.molar_mass, 2)} g/mol</span>` : ''}
          ${stoichPills}
          ${cif ? '<span class="badge badge-teal">CIF Structure Parsed</span>' : ''}
          ${descr ? '<span class="badge badge-green">Crystal Text Active</span>' : ''}
        </div>
        ${cifGridHtml}
        ${descrHtml}
      </div>

      <div class="card">
        <h3>Prediction Comparison Across Models ${knownVal !== null && knownVal !== undefined ? '<span class="note" style="font-weight:500;">(Red line = DFT / Target Reference)</span>' : ''}</h3>
        <div class="pred-chart-wrap">${barsHtml}</div>
      </div>

      <h2>Detailed Model Breakdown (${esc(res.property_name)} of ${esc(res.formula)})</h2>
      <div class="scroll">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Family</th>
              <th>Input Used</th>
              <th>Prediction (${esc(res.unit)})</th>
              ${knownVal !== null && knownVal !== undefined ? '<th>Error vs Ref</th>' : ''}
              ${isCls ? '<th>ROC AUC</th><th>Accuracy</th>' : '<th>Test R²</th><th>MAD:MAE</th><th>Test MAE</th><th>Test RMSE</th>'}
              <th>Footprint</th>
              <th>Details / Notes</th>
            </tr>
          </thead>
          <tbody>
            ${tableRowsHtml}
            <tr class="ensemble-row">
              <td><b>Unified Ensemble</b></td>
              <td><span class="badge badge-green">Multimodal Gateway</span></td>
              <td>Weighted Aggregation</td>
              <td><b>${fmt(ensVal)} ${esc(res.unit)}</b></td>
              ${knownVal !== null && knownVal !== undefined ? `<td class="mono">${res.error_vs_known ? `${res.error_vs_known.signed_error >= 0 ? '+' : ''}${fmt(res.error_vs_known.signed_error)}` : '-'}</td>` : ''}
              <td colspan="${isCls ? 4 : 6}" class="note">
                ${esc(res.ensemble_prediction?.method)}${res.ensemble_prediction?.label ? ` · <b>${esc(res.ensemble_prediction.label)}</b>` : ''} (±${fmt(res.ensemble_prediction?.spread_std)})
              </td>
            </tr>
          </tbody>
        </table>
      </div>

      <details class="card card-amber collapsible-card" open>
        <summary class="collapsible-summary">
          <span class="collapsible-title">LLM Prompt, Raw Output &amp; API Payload Inspector</span>
          <span class="note">Inspect exact prompts sent to LLM-Prop and few-shot LLMs</span>
        </summary>
        <div class="collapsible-body">
          <div class="inspector-tabs">
            <button type="button" class="inspector-btn on" data-pane="pane-prompt-prop">LLM-Prop Material Prompt</button>
            <button type="button" class="inspector-btn" data-pane="pane-prompt-paper">LLM4Mat-Bench Few-Shot Prompt</button>
            <button type="button" class="inspector-btn" data-pane="pane-json-raw">${rawReplies ? 'Raw LLM Replies &amp; JSON' : 'Full JSON Payload'}</button>
            <button type="button" class="btn-secondary" id="copy-inspector-btn" style="margin-left:auto;">Copy Active Text</button>
          </div>
          <div id="pane-prompt-prop" class="inspector-pane">
            <pre class="json-box">${esc(res.inputs_received?.prompt_preview || '')}</pre>
          </div>
          <div id="pane-prompt-paper" class="inspector-pane hidden">
            <pre class="json-box">${esc(res.inputs_received?.paper_prompt_preview || '')}</pre>
          </div>
          <div id="pane-json-raw" class="inspector-pane hidden">
            ${rawReplies ? `<p class="note" style="margin:0 0 6px;"><b>Raw Generative LLM Replies:</b></p><pre class="json-box" style="margin-bottom:12px;">${esc(rawReplies)}</pre>` : ''}
            <pre class="json-box">${esc(jsonPretty)}</pre>
          </div>
        </div>
      </details>
    `;
  }

  function wireInspectorTabs(scope = document) {
    const btns = scope.querySelectorAll('.inspector-btn');
    const panesList = scope.querySelectorAll('.inspector-pane');
    btns.forEach((btn) => {
      btn.addEventListener('click', () => {
        btns.forEach((b) => b.classList.toggle('on', b === btn));
        panesList.forEach((p) => p.classList.toggle('hidden', p.id !== btn.dataset.pane));
      });
    });
    const copyBtn = scope.querySelector('#copy-inspector-btn');
    copyBtn?.addEventListener('click', async () => {
      const activePane = scope.querySelector('.inspector-pane:not(.hidden) pre:last-of-type');
      if (!activePane) return;
      try {
        await navigator.clipboard.writeText(activePane.textContent);
        const orig = copyBtn.textContent;
        copyBtn.textContent = 'Copied!';
        setTimeout(() => { copyBtn.textContent = orig; }, 1400);
      } catch {
        copyBtn.textContent = 'Copy unavailable';
      }
    });
  }

  function renderSingleResults(res) {
    resultsContainer.innerHTML = buildSingleModelDetailHtml(res);
    wireInspectorTabs(resultsContainer);
  }

  function renderBatchResults(batch) {
    const isCls = batch.task === 'classification';
    const items = batch.items || [];
    const rowsHtml = items.map((item, idx) => {
      const p = item.predictions || {};
      const refHtml = item.file_target !== undefined && item.file_target !== null
        ? `File: ${fmt(item.file_target)}${item.abs_error !== undefined ? ` <small class="note">(|err| ${fmt(item.abs_error)})</small>` : ''}`
        : item.known
          ? `${item.known.label ? esc(item.known.label) : fmt(item.known.value)} <small class="note">(${esc(item.known.split)})</small>`
          : '<span class="note">Not in subset</span>';

      return `
        <tr class="batch-row-clickable" data-idx="${idx}" title="Click to inspect full model breakdown for ${esc(item.formula)}">
          <td>${esc(item.material_id || `#${idx + 1}`)}</td>
          <td><b>${esc(item.formula)}</b></td>
          <td>${fmt(p.rf?.value)}</td>
          <td>${fmt(p.xgb?.value)}</td>
          <td>${fmt(p.svr?.value)}</td>
          <td>${fmt(p.catboost?.value)}</td>
          <td><b>${fmt(p.crabnet?.value)}</b></td>
          <td>${fmt(p.textprop?.value)}</td>
          <td><b>${fmt(item.ensemble_prediction?.final_value)}</b>${item.ensemble_prediction?.label ? `<br><small class="note">${esc(item.ensemble_prediction.label)}</small>` : ''}</td>
          <td>${refHtml}</td>
        </tr>
      `;
    }).join('');

    resultsContainer.innerHTML = `
      <div class="result-hero">
        <div>
          <div class="hero-eyebrow">
            <span class="hero-pill">Batch File Benchmark</span>
            <span class="hero-pill">${esc(batch.source_file || 'Uploaded file')}</span>
            <span class="hero-pill">${esc(batch.property_name)}</span>
          </div>
          <div class="hero-main-value">${batch.count} Materials Evaluated</div>
          <div class="hero-sub">
            ${batch.batch_mae !== null && batch.batch_mae !== undefined
              ? `Batch Ensemble MAE vs file targets: <b>${fmt(batch.batch_mae)} ${esc(batch.unit)}</b>`
              : 'Click any row below to inspect per-model breakdown, crystal text, and LLM prompt details.'}
          </div>
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:8px; justify-content:flex-end;">
          <button type="button" class="btn-secondary" onclick="exportBatchCsv()">Download CSV</button>
          <button type="button" class="btn-secondary" onclick="exportBatchJson()">Download JSON</button>
        </div>
      </div>

      <div class="card" style="padding:12px 16px;">
        <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px;">
          <input type="text" id="batch-filter-input" placeholder="Filter formulas or IDs..." style="max-width:280px;">
          <span class="note">Click any row in the table to open its detailed model &amp; LLM prompt inspector below.</span>
        </div>
      </div>

      <div class="scroll">
        <table id="batch-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Formula</th>
              <th>RF</th>
              <th>XGBoost</th>
              <th>${isCls ? 'SVC' : 'SVR'}</th>
              <th>CatBoost</th>
              <th>CrabNet</th>
              <th>LLM-Prop</th>
              <th>Ensemble (${esc(batch.unit)})</th>
              <th>Reference / Split</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>

      <div id="batch-detail-drawer" style="margin-top:22px;"></div>
    `;

    const filterInput = document.getElementById('batch-filter-input');
    const tbodyRows = resultsContainer.querySelectorAll('#batch-table tbody tr');
    filterInput?.addEventListener('input', () => {
      const q = filterInput.value.trim().toLowerCase();
      tbodyRows.forEach((tr) => {
        tr.style.display = tr.textContent.toLowerCase().includes(q) ? '' : 'none';
      });
    });

    const drawer = document.getElementById('batch-detail-drawer');
    tbodyRows.forEach((tr) => {
      tr.addEventListener('click', () => {
        tbodyRows.forEach((r) => r.classList.remove('active-row'));
        tr.classList.add('active-row');
        const item = items[Number(tr.dataset.idx)];
        if (!item) return;
        item.source_mode = `Batch item (${item.material_id || item.formula})`;
        drawer.innerHTML = buildSingleModelDetailHtml(item);
        wireInspectorTabs(drawer);
        drawer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      });
    });
  }

  window.exportBatchCsv = () => {
    const table = document.getElementById('batch-table');
    if (!table) return;
    const rows = [...table.querySelectorAll('tr')].map((tr) =>
      [...tr.querySelectorAll('th,td')].map((td) => `"${td.innerText.replace(/"/g, '""')}"`).join(',')
    );
    const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'matbench_batch_predictions.csv';
    a.click();
    URL.revokeObjectURL(a.href);
  };

  window.exportBatchJson = () => {
    if (!lastBatchData) return;
    const blob = new Blob([JSON.stringify(lastBatchData, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'matbench_batch_predictions.json';
    a.click();
    URL.revokeObjectURL(a.href);
  };
})();
