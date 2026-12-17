const FEATURE_DESCRIPTIONS = {
  E: "Young's modulus (GPa) — elastic stiffness",
  TS: "Ultimate tensile strength (MPa)",
  YS: "Yield strength (MPa) — onset of plasticity",
  nu: "Poisson's ratio — lateral contraction",
  YS_TS: "Yield-to-tensile ratio (work-hardening indicator)",
  axial_amp: "Axial loading half-amplitude",
  shear_amp: "Shear loading half-amplitude",
  axial_mean: "Mean axial offset (tensile mean opens cracks)",
  shear_mean: "Mean shear offset",
  shear_axial_ratio: "Ratio of shear to axial amplitude",
  eq_amp_vm: "von Mises equivalent amplitude",
  eq_amp_chord: "Longest-chord equivalent amplitude (non-proportional standard)",
  nonprop: "Non-proportionality index (0 = in-phase line, 1 = circular)",
  phase_deg: "Phase lag between axial & shear channels (deg)",
  path_len: "Total arc length of 1 loading cycle in scaled plane",
  n_rev_axial: "Number of axial load reversals per cycle",
  n_rev_shear: "Number of shear load reversals per cycle",
  path_len_ratio: "Path length relative to proportional path of same amplitude",
  cp_normal_amp: "Max normal amplitude across candidate planes (0–180 deg)",
  cp_shear_amp: "Max shear amplitude across candidate planes (crack initiation)",
  cp_normal_max: "Peak normal stress/strain on max-shear plane (crack opening)",
  eq_amp_norm: "Yield-normalized equivalent amplitude (cross-alloy scale)",
  eq_amp_norm_ts: "TS-normalized equivalent amplitude",
  cp_shear_norm: "Yield-normalized critical-plane shear amplitude",
  fs_like: "Fatemi–Socie critical-plane damage parameter",
  mean_stress_norm: "Mean axial stress normalized by TS (HCF only)",
};

const state = {
  meta: null,
  mode: "strain",
  customPath: null,
  customFilename: null,
  lastPrediction: null,
  lastEnvelope: null,
  benchData: null,
  auditData: null,
};

const $ = (id) => document.getElementById(id);

function fmtCycles(x) {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  return x < 1e8 ? Math.round(x).toLocaleString("en-US") : x.toExponential(2);
}

function fmtNum(x, digits = 3) {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  return Number(x).toFixed(digits);
}

function showError(msg) {
  const el = $("errorBanner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
  } else {
    el.textContent = msg;
    el.classList.remove("hidden");
  }
}

function setModeUI(mode) {
  state.mode = mode;
  $("modeStrain").classList.toggle("active", mode === "strain");
  $("modeStress").classList.toggle("active", mode === "stress");

  const unit = mode === "strain" ? "strain" : "MPa";
  document.querySelectorAll(".unit-label").forEach((el) => (el.textContent = unit));

  $("modeHelp").textContent =
    mode === "strain"
      ? "Low-cycle fatigue (34 alloys, 913 tests). Strain is dimensionless."
      : "High-cycle fatigue (8 alloys, 252 tests). Stress is in MPa.";

  const info = state.meta.modes[mode];
  const alloySel = $("alloySelect");
  alloySel.innerHTML = "";
  const order = info.preset_order || Object.keys(info.presets);
  order.forEach((name) => {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    alloySel.appendChild(opt);
  });
  const customOpt = document.createElement("option");
  customOpt.value = "Custom alloy";
  customOpt.textContent = "Custom alloy";
  alloySel.appendChild(customOpt);

  // Set default amplitudes & sweep ranges
  if (mode === "strain") {
    $("axialAmp").value = "0.0040";
    $("axialAmp").step = "0.0005";
    $("shearAmp").value = "0.0060";
    $("shearAmp").step = "0.0005";
    $("envLo").value = "0.0010";
    $("envLo").step = "0.0005";
    $("envHi").value = "0.0200";
    $("envHi").step = "0.0010";
    $("envRatio").value = "1.5";
  } else {
    $("axialAmp").value = "250.0";
    $("axialAmp").step = "10";
    $("shearAmp").value = "150.0";
    $("shearAmp").step = "10";
    $("envLo").value = "150.0";
    $("envLo").step = "10";
    $("envHi").value = "700.0";
    $("envHi").step = "25";
    $("envRatio").value = "0.6";
  }

  const modelSel = $("modelSelect");
  modelSel.innerHTML = "";
  info.available_models.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = m.label;
    modelSel.appendChild(opt);
  });

  applyAlloyPreset();
}

function applyAlloyPreset() {
  const name = $("alloySelect").value;
  const info = state.meta.modes[state.mode];
  const props = info.presets[name] || { E: 200.0, TS: 600.0, YS: 400.0, nu: 0.3 };

  $("propE").value = props.E;
  $("propTS").value = props.TS;
  $("propYS").value = props.YS;
  $("propNu").value = props.nu;

  const pill = $("alloyStatus");
  pill.classList.remove("status-heldout", "status-train", "status-custom");
  if (name === "Custom alloy") {
    pill.textContent = "Custom alloy (treated as unseen)";
    pill.classList.add("status-custom");
  } else if (info.train_materials.includes(name)) {
    pill.textContent = "Training alloy (in-distribution)";
    pill.classList.add("status-train");
  } else {
    pill.textContent = `${name} — Held-out unseen alloy`;
    pill.classList.add("status-heldout");
  }
}

function currentProps() {
  return {
    E: parseFloat($("propE").value),
    TS: parseFloat($("propTS").value),
    YS: parseFloat($("propYS").value),
    nu: parseFloat($("propNu").value),
  };
}

async function runPrediction() {
  showError(null);
  const payload = {
    mode: state.mode,
    alloy: $("alloySelect").value,
    ...currentProps(),
    template: $("templateSelect").value,
    axial_amp: parseFloat($("axialAmp").value) || 0,
    shear_amp: parseFloat($("shearAmp").value) || 0,
    phase_deg: parseFloat($("phaseRange").value) || 0,
    model: $("modelSelect").value,
    custom_path: state.customPath,
  };

  try {
    const resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Prediction failed");
    state.lastPrediction = data;
    renderPrediction(data);
  } catch (err) {
    showError(err.message);
  }
}

function renderPrediction(r) {
  $("latencyBadge").textContent = `Inference: ${r.latency_ms} ms`;
  $("kpiNf").innerHTML = `${fmtCycles(r.Nf)} <span style="font-size:13px;font-weight:500;color:#64748b">cycles</span>`;
  $("kpiLogNf").innerHTML = `log<sub>10</sub> N<sub>f</sub> = ${fmtNum(r.log_nf, 2)}`;
  $("kpiInterval").textContent = `${fmtCycles(r.Nf_lo90)} – ${fmtCycles(r.Nf_hi90)}`;
  const factorSpread = Math.pow(10, r.hi90 - r.lo90);
  $("kpiRatio").textContent = `90% LOMO-CQR band (${factorSpread.toFixed(1)}× span)`;
  $("kpiSafe").innerHTML = `${fmtCycles(r.Nf_safe95)} <span style="font-size:13px;font-weight:500;color:#64748b">cycles</span>`;
  $("kpiPhysics").innerHTML = `${fmtCycles(r.physics_nf)} <span style="font-size:12px;font-weight:500;color:#64748b">(log ${fmtNum(r.physics_log_nf, 2)})</span>`;
  $("kpiAnchorName").textContent = `Baseline: ${r.baseline_name}`;

  const ood = $("oodBanner");
  if (r.out_of_domain && r.out_of_domain.length > 0) {
    ood.textContent = `Extrapolation notice: ${r.out_of_domain.join(", ")} outside training bounds — verify with 95% safe design life.`;
    ood.classList.remove("hidden");
  } else {
    ood.classList.add("hidden");
  }

  $("plainInterpretation").innerHTML =
    `<strong>Engineering Summary:</strong> For <strong>${r.alloy}</strong> under <strong>${
      state.customFilename ? state.customFilename : $("templateSelect").value
    }</strong> (${r.mode === "strain" ? "Strain LCF" : "Stress HCF"}), the model predicts failure at <strong>${fmtCycles(
      r.Nf
    )} cycles</strong>. Using material-grouped conformal calibration (LOMO-CQR), 95% of unseen alloys under this regime survive at least <strong>${fmtCycles(
      r.Nf_safe95
    )} cycles</strong>, with crack initiation predicted on critical plane <strong>&theta;* = ${r.theta_star.toFixed(0)}&deg;</strong>.`;

  renderPathPlot(r);
  renderPolarPlot(r);
  renderShapPlot(r);
  renderFeaturesTable(r);
}

const PLOT_CFG = { responsive: true, displayModeBar: false };
const BASE_LAYOUT = {
  paper_bgcolor: "#ffffff",
  plot_bgcolor: "#fafbfc",
  font: { family: "Inter, sans-serif", color: "#0f172a", size: 12 },
  margin: { l: 55, r: 20, t: 24, b: 46 },
};

function renderPathPlot(r) {
  const unit = r.mode === "strain" ? "strain" : "MPa";
  const x = r.path.map((p) => p[0]);
  const y = r.path.map((p) => p[1]);
  const t = r.path.map((_, i) => i);

  Plotly.newPlot(
    "plotPath",
    [
      {
        x,
        y,
        mode: "lines+markers",
        line: { color: "#94a3b8", width: 1.5 },
        marker: {
          size: 5,
          color: t,
          colorscale: [
            [0, "#1e3a5f"],
            [0.5, "#2563eb"],
            [1, "#b45309"],
          ],
          colorbar: { title: "Step", thickness: 10 },
        },
        hovertemplate: `Axial: %{x:.4g}<br>Shear: %{y:.4g}<extra></extra>`,
      },
    ],
    {
      ...BASE_LAYOUT,
      xaxis: { title: `Axial (${unit})`, gridcolor: "#e2e8f0", zerolinecolor: "#94a3b8" },
      yaxis: { title: `Shear (${unit})`, gridcolor: "#e2e8f0", zerolinecolor: "#94a3b8" },
    },
    PLOT_CFG
  );
}

function renderPolarPlot(r) {
  $("thetaStarMeta").textContent = `Max shear plane θ* = ${r.theta_star.toFixed(0)}°`;
  const maxR = Math.max(...r.shear_amp_profile) * 1.08;
  Plotly.newPlot(
    "plotPolar",
    [
      {
        type: "barpolar",
        r: r.shear_amp_profile,
        theta: r.theta,
        width: 2,
        marker: { color: "#2563eb", opacity: 0.72 },
        name: "Shear amplitude",
      },
      {
        type: "scatterpolar",
        r: [0, maxR],
        theta: [r.theta_star, r.theta_star],
        mode: "lines",
        line: { color: "#b45309", width: 3 },
        name: `θ* = ${r.theta_star.toFixed(0)}°`,
      },
    ],
    {
      ...BASE_LAYOUT,
      margin: { l: 30, r: 30, t: 28, b: 28 },
      polar: {
        bgcolor: "#fafbfc",
        sector: [0, 180],
        angularaxis: { direction: "counterclockwise", gridcolor: "#e2e8f0" },
        radialaxis: { gridcolor: "#e2e8f0" },
      },
      showlegend: true,
      legend: { orientation: "h", y: -0.05 },
    },
    PLOT_CFG
  );
}

function renderShapPlot(r) {
  const sorted = [...r.features]
    .sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap))
    .slice(0, 12)
    .reverse();

  Plotly.newPlot(
    "plotShap",
    [
      {
        type: "bar",
        orientation: "h",
        y: sorted.map((f) => `${f.name} = ${Number(f.value).toPrecision(3)}`),
        x: sorted.map((f) => f.shap),
        marker: {
          color: sorted.map((f) => (f.shap >= 0 ? "#047857" : "#b91c1c")),
        },
        hovertemplate: "%{y}<br>SHAP: %{x:+.4f} decades<extra></extra>",
      },
    ],
    {
      ...BASE_LAYOUT,
      margin: { l: 210, r: 24, t: 18, b: 44 },
      xaxis: {
        title: "Impact on log₁₀(N_f) [Green = Longer Life, Red = Shorter Life]",
        gridcolor: "#e2e8f0",
        zerolinecolor: "#475569",
      },
      yaxis: { automargin: true },
    },
    PLOT_CFG
  );
}

function renderFeaturesTable(r) {
  const tbody = $("featuresTable").querySelector("tbody");
  tbody.innerHTML = "";
  r.features.forEach((f) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${f.name}</td>
      <td class="num">${Number(f.value).toPrecision(5)}</td>
      <td class="num" style="color:${f.shap >= 0 ? "#047857" : "#b91c1c"}">${f.shap >= 0 ? "+" : ""}${f.shap.toFixed(4)}</td>
      <td>${FEATURE_DESCRIPTIONS[f.name] || ""}</td>
    `;
    tbody.appendChild(tr);
  });
}

async function runEnvelope() {
  showError(null);
  const aLo = parseFloat($("envLo").value);
  const aHi = parseFloat($("envHi").value);
  const ratio = parseFloat($("envRatio").value) || 0;
  const tpl = state.customPath ? "In-Phase Proportional" : $("templateSelect").value;

  try {
    const resp = await fetch("/api/envelope", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: state.mode,
        ...currentProps(),
        template: tpl,
        a_lo: aLo,
        a_hi: aHi,
        ratio,
        phase_deg: parseFloat($("phaseRange").value) || 0,
        model: $("modelSelect").value,
        n: 30,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Envelope failed");
    state.lastEnvelope = data.rows;
    $("envLatency").textContent = `30-point sweep computed in ${data.latency_ms} ms`;
    renderEnvelopePlot(data.rows);
  } catch (err) {
    showError(err.message);
  }
}

function renderEnvelopePlot(rows) {
  const unit = state.mode === "strain" ? "strain" : "MPa";
  const amps = rows.map((r) => r.axial_amp);
  const nf = rows.map((r) => Math.pow(10, r.log_nf));
  const lo90 = rows.map((r) => Math.pow(10, r.lo90));
  const hi90 = rows.map((r) => Math.pow(10, r.hi90));
  const lb95 = rows.map((r) => Math.pow(10, r.lb95));

  Plotly.newPlot(
    "plotEnvelope",
    [
      { x: lo90, y: amps, mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
      {
        x: hi90,
        y: amps,
        mode: "lines",
        fill: "tonextx",
        fillcolor: "rgba(37, 99, 235, 0.16)",
        line: { width: 0 },
        name: "90% Conformal Band (LOMO-CQR)",
      },
      {
        x: lb95,
        y: amps,
        mode: "lines",
        line: { color: "#b45309", width: 2, dash: "dash" },
        name: "95% Safe Design Life",
      },
      {
        x: nf,
        y: amps,
        mode: "lines+markers",
        line: { color: "#1e3a5f", width: 2.8 },
        marker: { size: 4 },
        name: "Point Prediction",
      },
    ],
    {
      ...BASE_LAYOUT,
      margin: { l: 70, r: 24, t: 24, b: 54 },
      xaxis: { type: "log", title: "Cycles to Failure (N_f)", gridcolor: "#e2e8f0" },
      yaxis: { type: "log", title: `Axial Amplitude (${unit})`, gridcolor: "#e2e8f0" },
      legend: { x: 0.98, xanchor: "right", y: 0.98, bgcolor: "rgba(255,255,255,0.88)" },
    },
    PLOT_CFG
  );
}

async function loadBenchmarks() {
  const resp = await fetch(`/api/benchmarks?mode=${state.mode}`);
  const data = await resp.json();
  state.benchData = data;

  $("benchModeNote").textContent =
    state.mode === "strain"
      ? "Held-out unseen alloy: S460N steel (39 tests) + unseen intermediate angles 22.5°–60° (50 tests)"
      : "Held-out unseen alloy: LY12CZ aluminium (14 tests) + unseen intermediate angles (31 tests)";

  // Benchmark summary table
  const byModel = {};
  data.benchmark_summary.forEach((r) => {
    byModel[r.model] = byModel[r.model] || {};
    byModel[r.model][r.slice] = r;
  });
  const tbody = $("benchTable").querySelector("tbody");
  tbody.innerHTML = "";
  Object.entries(byModel)
    .sort((a, b) => (b[1].all_test?.["Factor_of_2 (%)"] || 0) - (a[1].all_test?.["Factor_of_2 (%)"] || 0))
    .forEach(([m, slices]) => {
      const all = slices.all_test || {};
      const mat = slices["held-out material"] || {};
      const ld = slices["held-out loading"] || {};
      const tr = document.createElement("tr");
      if (m === "XGB_Monotonic" || m === "PG_Residual_XGB") tr.classList.add("row-highlight");
      tr.innerHTML = `
        <td class="mono">${m}</td>
        <td class="num">${fmtNum(all.RMSE_log, 3)}</td>
        <td class="num">${fmtNum(all.R2, 3)}</td>
        <td class="num"><strong>${fmtNum(all["Factor_of_2 (%)"], 1)}%</strong></td>
        <td class="num">${fmtNum(mat["Factor_of_2 (%)"], 1)}%</td>
        <td class="num">${fmtNum(ld["Factor_of_2 (%)"], 1)}%</td>
        <td class="num">${fmtNum(all["Non_Conservative_Over2x (%)"], 1)}%</td>
      `;
      tbody.appendChild(tr);
    });

  // Parity model dropdowns
  const prRows = data.predictions_official;
  if (prRows.length > 0) {
    const cols = Object.keys(prRows[0]).filter(
      (c) => !["load", "material_name", "loading_type", "test_reason", "y_true", "mode"].includes(c)
    );
    const sel = $("parityModelSelect");
    sel.innerHTML = "";
    cols.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      if (c === "XGB_Monotonic") opt.selected = true;
      sel.appendChild(opt);
    });
    renderParity("plotParityOfficial", prRows, sel.value, "Official Hold-Out");
  }

  const lmRows = data.lomo_predictions;
  if (lmRows.length > 0) {
    const cols = Object.keys(lmRows[0]).filter(
      (c) => !["load", "material_name", "loading_type", "family", "y_true"].includes(c)
    );
    const sel = $("lomoModelSelect");
    sel.innerHTML = "";
    cols.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      if (c === "XGB_Monotonic") opt.selected = true;
      sel.appendChild(opt);
    });
    renderParity("plotParityLomo", lmRows, sel.value, "LOMO Unseen Alloys");
  }

  // Monotonicity table
  const mBody = $("monoTable").querySelector("tbody");
  mBody.innerHTML = "";
  data.monotonicity_test.forEach((r) => {
    const tr = document.createElement("tr");
    const ok = r["violation_rate (%)"] === 0;
    tr.innerHTML = `
      <td class="mono">${r.model}</td>
      <td>${r.sweep}</td>
      <td class="num">${r.violating_cases} / ${r.n_cases}</td>
      <td class="num" style="color:${ok ? "#047857" : "#b91c1c"};font-weight:600">${fmtNum(r["violation_rate (%)"], 1)}%</td>
    `;
    mBody.appendChild(tr);
  });

  // Conformal table
  const cBody = $("conformalTable").querySelector("tbody");
  cBody.innerHTML = "";
  data.conformal_audit
    .filter((r) => ["all_test", "held-out material", "LOMO pooled (all alloys)"].includes(r.slice))
    .forEach((r) => {
      const tr = document.createElement("tr");
      if (r.method === "LOMO_CQR") tr.classList.add("row-highlight");
      tr.innerHTML = `
        <td>${r.scope} (${r.slice})</td>
        <td class="mono">${r.method}</td>
        <td class="num"><strong>${fmtNum(r["Empirical_Coverage (%)"], 1)}%</strong></td>
        <td class="num">${fmtNum(r.Mean_Interval_Width_log, 2)}</td>
        <td class="num">${fmtNum(r["Lower_Bound_Safety_Rate (%)"], 1)}%</td>
      `;
      cBody.appendChild(tr);
    });

  // Feature ablation table
  const aBody = $("ablationTable").querySelector("tbody");
  aBody.innerHTML = "";
  data.feature_ablation.forEach((r) => {
    const tr = document.createElement("tr");
    if (r.variant && r.variant.startsWith("Full")) tr.classList.add("row-highlight");
    tr.innerHTML = `
      <td>${r.variant}</td>
      <td class="num">${r.n_features}</td>
      <td class="num">${fmtNum(r["RMSE[all_test]"], 3)}</td>
      <td class="num">${fmtNum(r["Fo2[all_test] (%)"], 1)}%</td>
      <td class="num">${fmtNum(r["Fo2[held-out material] (%)"], 1)}%</td>
      <td class="num">${fmtNum(r["Fo2[held-out loading] (%)"], 1)}%</td>
    `;
    aBody.appendChild(tr);
  });
}

function renderParity(divId, rows, modelCol, label) {
  const yTrue = rows.map((r) => r.y_true);
  const yPred = rows.map((r) => r[modelCol]);
  const lo = Math.min(...yTrue, ...yPred) - 0.3;
  const hi = Math.max(...yTrue, ...yPred) + 0.3;
  const f2 = Math.log10(2);

  Plotly.newPlot(
    divId,
    [
      { x: [lo, hi], y: [lo, hi], mode: "lines", line: { color: "#475569", width: 1.5 }, name: "1:1 Ideal" },
      { x: [lo, hi], y: [lo + f2, hi + f2], mode: "lines", line: { color: "#94a3b8", dash: "dot" }, name: "Factor of 2" },
      { x: [lo, hi], y: [lo - f2, hi - f2], mode: "lines", line: { color: "#94a3b8", dash: "dot" }, showlegend: false },
      {
        x: yTrue,
        y: yPred,
        mode: "markers",
        marker: { size: 6, color: "#1e3a5f", opacity: 0.78 },
        text: rows.map((r) => `${r.material_name} | ${r.loading_type}`),
        hovertemplate: "%{text}<br>Measured: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>",
        name: modelCol,
      },
    ],
    {
      ...BASE_LAYOUT,
      xaxis: { title: "Measured log₁₀(N_f)", gridcolor: "#e2e8f0" },
      yaxis: { title: "Predicted log₁₀(N_f)", gridcolor: "#e2e8f0" },
      legend: { x: 0.02, y: 0.98, bgcolor: "rgba(255,255,255,0.85)" },
    },
    PLOT_CFG
  );
}

async function loadAudit() {
  if (state.auditData) return;
  const resp = await fetch("/api/audit");
  const data = await resp.json();
  state.auditData = data;

  const counts = {};
  data.cleaning_log.forEach((r) => (counts[r.fix] = (counts[r.fix] || 0) + 1));

  const kpiDiv = $("auditKpis");
  kpiDiv.innerHTML = "";
  Object.entries(counts).forEach(([fix, cnt]) => {
    const card = document.createElement("div");
    card.className = "kpi-card";
    card.innerHTML = `
      <div class="kpi-label">${fix}</div>
      <div class="kpi-value mono">${cnt} <span style="font-size:13px;font-weight:500;color:#64748b">files</span></div>
    `;
    kpiDiv.appendChild(card);
  });

  const filter = $("fixFilter");
  Object.keys(counts).forEach((fix) => {
    const opt = document.createElement("option");
    opt.value = fix;
    opt.textContent = `${fix} (${counts[fix]})`;
    filter.appendChild(opt);
  });

  renderAuditLogTable("ALL");

  const abBody = $("auditAblationTable").querySelector("tbody");
  abBody.innerHTML = "";
  data.ablation_pooled.forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${r.mode}</td>
      <td>${r["affected alloys"]} (${r.rows})</td>
      <td class="num">${r.n}</td>
      <td class="num">${fmtNum(r["RMSE clean"], 3)} &rarr; ${fmtNum(r["RMSE uncleaned"], 3)}</td>
      <td class="num">+${fmtNum(r.dRMSE, 3)}</td>
      <td class="num">${fmtNum(r["Fo2 clean (%)"], 1)}%</td>
    `;
    abBody.appendChild(tr);
  });

  const magGroups = {};
  data.corruption_magnitude.forEach((r) => {
    const key = `${r.mode}|${r.fix}`;
    if (!magGroups[key]) magGroups[key] = { mode: r.mode, fix: r.fix, vals: [] };
    magGroups[key].vals.push(r["eq_amp_chord_dirty/clean"]);
  });
  const magBody = $("auditMagTable").querySelector("tbody");
  magBody.innerHTML = "";
  Object.values(magGroups).forEach((g) => {
    const mean = g.vals.reduce((a, b) => a + b, 0) / g.vals.length;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${g.mode}</td>
      <td>${g.fix}</td>
      <td class="num">${g.vals.length}</td>
      <td class="num">${mean.toFixed(3)}&times;</td>
    `;
    magBody.appendChild(tr);
  });
}

function renderAuditLogTable(fixFilter) {
  const rows =
    fixFilter === "ALL"
      ? state.auditData.cleaning_log
      : state.auditData.cleaning_log.filter((r) => r.fix === fixFilter);
  const tbody = $("auditLogTable").querySelector("tbody");
  tbody.innerHTML = "";
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${r.mode}</td>
      <td class="mono">${r.load}</td>
      <td>${r.fix}</td>
    `;
    tbody.appendChild(tr);
  });
}

function downloadCsv(filename, csvText) {
  const blob = new Blob([csvText], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}

async function init() {
  const resp = await fetch("/api/metadata");
  state.meta = await resp.json();

  const tplSel = $("templateSelect");
  state.meta.templates.forEach((t) => {
    const opt = document.createElement("option");
    opt.value = t;
    opt.textContent = t;
    if (t === "Out-of-Phase Ellipse") opt.selected = true;
    tplSel.appendChild(opt);
  });

  setModeUI("strain");

  // Event listeners
  $("modeStrain").addEventListener("click", async () => {
    setModeUI("strain");
    await runPrediction();
    await loadBenchmarks();
  });
  $("modeStress").addEventListener("click", async () => {
    setModeUI("stress");
    await runPrediction();
    await loadBenchmarks();
  });
  $("alloySelect").addEventListener("change", () => {
    applyAlloyPreset();
    runPrediction();
  });
  $("phaseRange").addEventListener("input", (e) => {
    $("phaseVal").textContent = `${e.target.value}°`;
  });
  $("btnPredict").addEventListener("click", runPrediction);
  $("btnEnvelope").addEventListener("click", runEnvelope);

  $("csvFile").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const up = await fetch("/api/parse-csv", { method: "POST", body: fd });
    const res = await up.json();
    if (!up.ok) {
      showError(res.detail || "CSV parse error");
      return;
    }
    state.customPath = res.path;
    state.customFilename = res.filename;
    $("csvName").textContent = `${res.filename} (${res.n_points} pts)`;
    $("csvStatus").classList.remove("hidden");
    $("templateSelect").disabled = true;
    runPrediction();
  });

  $("btnClearCsv").addEventListener("click", () => {
    state.customPath = null;
    state.customFilename = null;
    $("csvFile").value = "";
    $("csvStatus").classList.add("hidden");
    $("templateSelect").disabled = false;
    runPrediction();
  });

  $("parityModelSelect").addEventListener("change", (e) => {
    if (state.benchData) renderParity("plotParityOfficial", state.benchData.predictions_official, e.target.value, "Official Hold-Out");
  });
  $("lomoModelSelect").addEventListener("change", (e) => {
    if (state.benchData) renderParity("plotParityLomo", state.benchData.lomo_predictions, e.target.value, "LOMO Unseen Alloys");
  });
  $("fixFilter").addEventListener("change", (e) => renderAuditLogTable(e.target.value));

  $("btnExportPred").addEventListener("click", () => {
    if (!state.lastPrediction) return;
    const r = state.lastPrediction;
    const headers = ["mode", "alloy", "Nf_pred", "log10_Nf", "Nf_lo90", "Nf_hi90", "Nf_safe95", "physics_log10_Nf", ...r.features.map((f) => f.name)];
    const values = [r.mode, r.alloy, r.Nf, r.log_nf, r.Nf_lo90, r.Nf_hi90, r.Nf_safe95, r.physics_log_nf, ...r.features.map((f) => f.value)];
    downloadCsv("fatigue_prediction.csv", `${headers.join(",")}\n${values.join(",")}\n`);
  });

  $("btnExportPath").addEventListener("click", () => {
    if (!state.lastPrediction) return;
    const csv = state.lastPrediction.path.map((p) => `${p[0]},${p[1]}`).join("\n");
    downloadCsv("loading_path_241x2.csv", csv);
  });

  $("btnExportEnv").addEventListener("click", () => {
    if (!state.lastEnvelope) return;
    const headers = Object.keys(state.lastEnvelope[0]);
    const lines = [headers.join(","), ...state.lastEnvelope.map((row) => headers.map((h) => row[h]).join(","))];
    downloadCsv(`${state.mode}_envelope.csv`, lines.join("\n"));
  });

  // Tab switching
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", async () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(btn.dataset.tab).classList.add("active");

      if (btn.dataset.tab === "tab-envelope" && !state.lastEnvelope) await runEnvelope();
      if (btn.dataset.tab === "tab-benchmarks" && !state.benchData) await loadBenchmarks();
      if (btn.dataset.tab === "tab-audit" && !state.auditData) await loadAudit();

      window.dispatchEvent(new Event("resize"));
    });
  });

  await runPrediction();
}

init();
