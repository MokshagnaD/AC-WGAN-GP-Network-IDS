const state = {
  health: null,
  metrics: null,
  loopTimer: null,
  loopRunning: false,
  loopIteration: 0,
  loopCycleIdx: 0,
  loopHistory: [],
};

const TAB_META = {
  overview: [
    "Overview & Evaluation Metrics",
    "Held-out real accuracy, confusion matrices, and synthetic E2E recognition",
  ],
  simulator: [
    "Live Traffic & Attack Loop Simulator",
    "Continuously generate AC-WGAN-GP attack bursts and monitor XGBoost detection",
  ],
  inspector: [
    "Network Flow Inspector",
    "Load or edit all 29 flow features and inspect per-class probabilities & Z-scores",
  ],
  ganlab: [
    "AC-WGAN-GP Quality & Paper Figures",
    "Per-class feature diversity, correlation alignment, and publication charts",
  ],
};

function showToast(msg, isError = false) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.borderColor = isError ? "#ef4444" : "#38bdf8";
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 3200);
}

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function setupNavigation() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      document.querySelectorAll(".nav-item").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${tab}`).classList.add("active");
      document.getElementById("pageTitle").textContent = TAB_META[tab][0];
      document.getElementById("pageSubtitle").textContent = TAB_META[tab][1];
    });
  });
}

function populateSelectors(health) {
  const simClass = document.getElementById("simClass");
  const inspClass = document.getElementById("inspClass");
  simClass.innerHTML = `<option value="cycle">Loop All ${health.num_classes} Classes (Cycle)</option>`;
  inspClass.innerHTML = "";

  health.classes.forEach((cls) => {
    const opt1 = document.createElement("option");
    opt1.value = cls.id;
    opt1.textContent = `${cls.id}: ${cls.name}`;
    simClass.appendChild(opt1);

    const opt2 = document.createElement("option");
    opt2.value = cls.id;
    opt2.textContent = `${cls.id}: ${cls.name}`;
    inspClass.appendChild(opt2);
  });

  const formGrid = document.getElementById("featureFormGrid");
  formGrid.innerHTML = "";
  health.features.forEach((feat) => {
    const label = document.createElement("label");
    label.innerHTML = `<span>${feat}</span><input type="number" step="any" data-feature="${feat}" value="0" />`;
    formGrid.appendChild(label);
  });
}

function renderOverview(data) {
  const m = data.metrics;
  if (!m) {
    document.getElementById("kpiRealAcc").textContent = "Not run";
    document.getElementById("perClassComparison").innerHTML =
      '<p class="muted">Click <strong>Run Evaluation</strong> to compute metrics.</p>';
    return;
  }

  const realProp = m.real_evaluation?.proposed;
  const realBase = m.real_evaluation?.baseline;
  const e2eProp = m.end_to_end?.proposed || m.end_to_end?.baseline;

  document.getElementById("kpiRealAcc").textContent = realProp
    ? `${(realProp.accuracy * 100).toFixed(2)}%`
    : "N/A";
  document.getElementById("kpiRealSub").textContent = realBase
    ? `Baseline: ${(realBase.accuracy * 100).toFixed(2)}%`
    : "Local CSVs needed for real test";

  document.getElementById("kpiMacroF1").textContent = realProp
    ? realProp.f1_macro.toFixed(4)
    : "N/A";
  document.getElementById("kpiF1Sub").textContent = realBase
    ? `Baseline F1: ${realBase.f1_macro.toFixed(4)}`
    : "Macro-averaged across 6 classes";

  document.getElementById("kpiGanAcc").textContent = e2eProp
    ? `${(e2eProp.overall_sample_accuracy * 100).toFixed(2)}%`
    : "N/A";
  document.getElementById("kpiGanSub").textContent = e2eProp
    ? `Batch Match: ${(e2eProp.batch_match_accuracy * 100).toFixed(0)}%`
    : "";

  const corrList = (m.gan_quality || []).map((g) => g.corr_mae).filter((v) => v !== null);
  document.getElementById("kpiCorrMae").textContent = corrList.length
    ? (corrList.reduce((a, b) => a + b, 0) / corrList.length).toFixed(4)
    : "N/A";

  const barsEl = document.getElementById("perClassComparison");
  barsEl.innerHTML = "";
  const classes = state.health?.classes || [];
  if (realProp?.per_class) {
    classes.forEach((cls) => {
      const pAcc = realProp.per_class[cls.name]?.accuracy ?? 0;
      const bAcc = realBase?.per_class?.[cls.name]?.accuracy ?? null;
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = `
        <div class="bar-meta">
          <strong>${cls.name}</strong>
          <span>Proposed: ${(pAcc * 100).toFixed(2)}%${bAcc !== null ? ` &bull; Base: ${(bAcc * 100).toFixed(2)}%` : ""}</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${(pAcc * 100).toFixed(1)}%"></div></div>
        ${bAcc !== null ? `<div class="bar-track"><div class="bar-fill muted-bar" style="width:${(bAcc * 100).toFixed(1)}%"></div></div>` : ""}
      `;
      barsEl.appendChild(row);
    });
  } else {
    barsEl.innerHTML = '<p class="muted">Real CSV dataset not present locally; synthetic E2E metrics are active.</p>';
  }

  renderConfusionMatrix();
  renderGanTab(data);
}

function renderConfusionMatrix() {
  const wrap = document.getElementById("confusionMatrixWrap");
  const key = document.getElementById("cmModelSelect").value;
  const cm = state.metrics?.metrics?.real_evaluation?.[key]?.confusion_matrix;
  const classes = state.health?.classes || [];
  if (!cm || !classes.length) {
    wrap.innerHTML = '<p class="muted">Confusion matrix unavailable without local evaluation dataset.</p>';
    return;
  }

  const n = classes.length;
  const grid = document.createElement("div");
  grid.className = "cm-grid";
  grid.style.gridTemplateColumns = `90px repeat(${n}, minmax(54px, 1fr))`;

  grid.appendChild(document.createElement("div"));
  classes.forEach((c) => {
    const h = document.createElement("div");
    h.className = "cm-head";
    h.textContent = c.name;
    grid.appendChild(h);
  });

  cm.forEach((row, rIdx) => {
    const rowSum = Math.max(row.reduce((a, b) => a + b, 0), 1);
    const lbl = document.createElement("div");
    lbl.className = "cm-head";
    lbl.style.textAlign = "right";
    lbl.textContent = classes[rIdx].name;
    grid.appendChild(lbl);

    row.forEach((val, cIdx) => {
      const pct = (val / rowSum) * 100;
      const cell = document.createElement("div");
      cell.className = "cm-cell";
      const alpha = Math.max(0.08, Math.min(0.85, pct / 100));
      cell.style.background =
        rIdx === cIdx
          ? `rgba(56, 189, 248, ${alpha})`
          : `rgba(239, 68, 68, ${Math.min(0.65, (pct / 100) * 1.4)})`;
      cell.textContent = `${pct.toFixed(1)}%`;
      cell.title = `True ${classes[rIdx].name} -> Pred ${classes[cIdx].name}: ${val} samples`;
      grid.appendChild(cell);
    });
  });

  wrap.innerHTML = "";
  wrap.appendChild(grid);
}

function renderGanTab(data) {
  const tbody = document.getElementById("ganQualityBody");
  tbody.innerHTML = "";
  (data.metrics?.gan_quality || []).forEach((g) => {
    const tr = document.createElement("tr");
    const badgeClass = g.quality === "GOOD" ? "ok" : "err";
    tr.innerHTML = `
      <td><strong>${g.class}</strong></td>
      <td>${g.fake_std}</td>
      <td>${g.real_std ?? "--"}</td>
      <td>${g.std_ratio ?? "--"}</td>
      <td>${g.mean_error ?? "--"}</td>
      <td>${g.corr_mae ?? "--"}</td>
      <td>${g.unique_pct}%</td>
      <td><span class="badge ${badgeClass}">${g.quality}</span></td>
    `;
    tbody.appendChild(tr);
  });

  const graphsGrid = document.getElementById("graphsGrid");
  graphsGrid.innerHTML = "";
  (data.graphs || []).forEach((file) => {
    const card = document.createElement("div");
    card.className = "graph-card";
    card.innerHTML = `
      <h4>${file.replace(/_/g, " ").replace(".png", "").toUpperCase()}</h4>
      <img src="/results/${file}?t=${Date.now()}" alt="${file}" loading="lazy" />
    `;
    graphsGrid.appendChild(card);
  });
}

function drawLoopChart() {
  const canvas = document.getElementById("loopTrendCanvas");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75, 1.0].forEach((lvl) => {
    const y = h - 20 - lvl * (h - 40);
    ctx.beginPath();
    ctx.moveTo(32, y);
    ctx.lineTo(w - 14, y);
    ctx.stroke();
  });

  const pts = state.loopHistory.slice(-30);
  if (!pts.length) return;

  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  pts.forEach((p, idx) => {
    const x = 36 + (idx / Math.max(pts.length - 1, 1)) * (w - 56);
    const y = h - 20 - p.sample_accuracy * (h - 40);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  pts.forEach((p, idx) => {
    const x = 36 + (idx / Math.max(pts.length - 1, 1)) * (w - 56);
    const y = h - 20 - p.sample_accuracy * (h - 40);
    ctx.fillStyle = p.match ? "#22c55e" : "#ef4444";
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
  });
}

async function runOneSimulationStep() {
  const sel = document.getElementById("simClass").value;
  const nClasses = state.health?.num_classes || 6;
  let labelId = 0;
  if (sel === "cycle") {
    labelId = state.loopCycleIdx % nClasses;
    state.loopCycleIdx += 1;
  } else {
    labelId = parseInt(sel, 10);
  }

  const res = await api("/api/simulate", {
    method: "POST",
    body: JSON.stringify({
      label_id: labelId,
      n_samples: parseInt(document.getElementById("simSamples").value || "300", 10),
      model: document.getElementById("simModel").value,
    }),
  });

  state.loopIteration += 1;
  state.loopHistory.push(res);

  const badge = document.getElementById("burstVerdictBadge");
  badge.textContent = res.match
    ? `MATCH: ${res.predicted_class} (${(res.sample_accuracy * 100).toFixed(1)}%)`
    : `MISMATCH: ${res.predicted_class}`;
  badge.className = `badge ${res.match ? "ok" : "err"}`;

  const probsEl = document.getElementById("burstProbBars");
  probsEl.innerHTML = "";
  res.probabilities.forEach((p) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-meta">
        <span>${p.class}${p.label_id === res.target_label_id ? " (Target)" : ""}</span>
        <span>Prob: ${(p.mean_prob * 100).toFixed(2)}% &bull; Share: ${(p.sample_share * 100).toFixed(1)}%</span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${(p.mean_prob * 100).toFixed(1)}%"></div></div>
    `;
    probsEl.appendChild(row);
  });

  const avgAcc =
    state.loopHistory.reduce((acc, item) => acc + item.sample_accuracy, 0) /
    state.loopHistory.length;
  document.getElementById("loopAvgAccBadge").textContent = `Avg: ${(avgAcc * 100).toFixed(2)}%`;
  document.getElementById("loopStatusText").textContent = `${state.loopRunning ? "Running" : "Idle"} • ${state.loopIteration} iterations`;

  const row0 = res.preview_rows[0] || {};
  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td>${res.timestamp}</td>
    <td>${res.target_class}</td>
    <td><span class="badge ${res.match ? "ok" : "err"}">${res.predicted_class}</span></td>
    <td>${(res.sample_accuracy * 100).toFixed(1)}%</td>
    <td>${res.diversity}</td>
    <td>${row0["Flow Duration"] ?? "--"}</td>
    <td>${row0["Pkt Len Mean"] ?? "--"}</td>
    <td>${row0["Flow Byts/s"] ?? "--"}</td>
  `;
  const tbody = document.getElementById("loopLogBody");
  tbody.prepend(tr);
  while (tbody.children.length > 25) tbody.removeChild(tbody.lastChild);

  drawLoopChart();
}

function startLoop() {
  if (state.loopRunning) return;
  state.loopRunning = true;
  document.getElementById("startLoopBtn").disabled = true;
  document.getElementById("stopLoopBtn").disabled = false;

  const tick = async () => {
    if (!state.loopRunning) return;
    try {
      await runOneSimulationStep();
    } catch (err) {
      showToast(err.message, true);
      stopLoop();
      return;
    }
    if (state.loopRunning) {
      const delay = Math.max(250, parseInt(document.getElementById("simInterval").value || "1000", 10));
      state.loopTimer = setTimeout(tick, delay);
    }
  };
  tick();
}

function stopLoop() {
  state.loopRunning = false;
  if (state.loopTimer) {
    clearTimeout(state.loopTimer);
    state.loopTimer = null;
  }
  document.getElementById("startLoopBtn").disabled = false;
  document.getElementById("stopLoopBtn").disabled = true;
  document.getElementById("loopStatusText").textContent = `Stopped • ${state.loopIteration} iterations`;
}

async function loadInspectorSample() {
  try {
    const data = await api("/api/sample", {
      method: "POST",
      body: JSON.stringify({
        label_id: parseInt(document.getElementById("inspClass").value, 10),
        source: document.getElementById("inspSource").value,
      }),
    });
    Object.entries(data.features).forEach(([k, v]) => {
      const input = document.querySelector(`#featureFormGrid input[data-feature="${k}"]`);
      if (input) input.value = v;
    });
    showToast(`Loaded ${data.class} flow (${data.source.toUpperCase()})`);
    await classifyInspectorFlow();
  } catch (err) {
    showToast(err.message, true);
  }
}

async function classifyInspectorFlow() {
  try {
    const features = {};
    document.querySelectorAll("#featureFormGrid input").forEach((inp) => {
      features[inp.dataset.feature] = parseFloat(inp.value || "0");
    });
    const res = await api("/api/classify", {
      method: "POST",
      body: JSON.stringify({
        features,
        model: document.getElementById("inspModel").value,
      }),
    });

    const badge = document.getElementById("inspVerdictBadge");
    badge.textContent = res.is_attack ? "ATTACK DETECTED" : "BENIGN";
    badge.className = `badge ${res.is_attack ? "err" : "ok"}`;

    const probBars = res.probabilities
      .map(
        (p) => `
        <div class="bar-row">
          <div class="bar-meta"><span>${p.class}</span><span>${(p.prob * 100).toFixed(2)}%</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${(p.prob * 100).toFixed(1)}%"></div></div>
        </div>`
      )
      .join("");

    const zRows = res.top_z_features
      .map(
        (f) => `<tr><td>${f.feature}</td><td>${f.raw_value}</td><td>${f.z_score}</td></tr>`
      )
      .join("");

    document.getElementById("inspResultBox").innerHTML = `
      <div class="verdict-box">
        <div class="verdict-title">${res.predicted_class}</div>
        <p class="muted">Confidence: ${(res.confidence * 100).toFixed(2)}% &bull; Model: ${res.model_used}</p>
      </div>
      <div class="bars-container">${probBars}</div>
      <table class="data-table">
        <thead><tr><th>Top Indicator</th><th>Raw Value</th><th>Z-Score</th></tr></thead>
        <tbody>${zRows}</tbody>
      </table>
    `;
  } catch (err) {
    showToast(err.message, true);
  }
}

async function refreshMetrics() {
  const data = await api("/api/metrics");
  state.metrics = data;
  renderOverview(data);
}

async function init() {
  setupNavigation();
  try {
    const health = await api("/api/health");
    state.health = health;
    document.getElementById("healthText").textContent = `Ready (${health.models.join(", ")})`;
    document.getElementById("datasetStatus").textContent = health.datasets_available
      ? "Local CSV datasets connected"
      : "Standalone mode (models only)";
    populateSelectors(health);
    await refreshMetrics();
    await loadInspectorSample();
  } catch (err) {
    document.getElementById("healthText").textContent = "Connection Error";
    showToast(err.message, true);
  }

  document.getElementById("cmModelSelect").addEventListener("change", renderConfusionMatrix);
  document.getElementById("refreshBtn").addEventListener("click", async () => {
    await refreshMetrics();
    showToast("Metrics refreshed");
  });
  document.getElementById("runEvalBtn").addEventListener("click", async () => {
    const btn = document.getElementById("runEvalBtn");
    btn.disabled = true;
    btn.textContent = "Evaluating...";
    try {
      await api("/api/evaluate", { method: "POST", body: JSON.stringify({ samples_per_class: 30000 }) });
      await refreshMetrics();
      showToast("Evaluation & charts updated!");
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Evaluation";
    }
  });

  document.getElementById("startLoopBtn").addEventListener("click", startLoop);
  document.getElementById("stopLoopBtn").addEventListener("click", stopLoop);
  document.getElementById("singleBurstBtn").addEventListener("click", () =>
    runOneSimulationStep().catch((e) => showToast(e.message, true))
  );
  document.getElementById("clearLoopBtn").addEventListener("click", () => {
    state.loopHistory = [];
    state.loopIteration = 0;
    state.loopCycleIdx = 0;
    document.getElementById("loopLogBody").innerHTML = "";
    document.getElementById("loopStatusText").textContent = "Idle • 0 iterations";
    document.getElementById("loopAvgAccBadge").textContent = "Avg: --";
    drawLoopChart();
  });

  document.getElementById("loadSampleBtn").addEventListener("click", loadInspectorSample);
  document.getElementById("classifyFlowBtn").addEventListener("click", classifyInspectorFlow);
}

window.addEventListener("DOMContentLoaded", init);
