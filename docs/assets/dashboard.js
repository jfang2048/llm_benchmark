/* NVIDIA A100 (80GB) Large-Scale (32B-72B) Open-Weight LLM Benchmark Dashboard.
 * Fully static, client-side interactive Plotly rendering from embedded current.json. */
"use strict";

const D = JSON.parse(document.getElementById("bench-data").textContent);

const modelByArm = {};
D.models.forEach((m) => { modelByArm[m.arm] = m; });

const summaryByArm = {};
D.summaries.forEach((s) => { summaryByArm[s.arm] = s; });

const state = {
  cohort: "all",
  models: new Set(D.models.map((m) => m.arm)),
  shapeMetric: "prefill_tps_mean",
  taskCategory: "all",
  taskModel: "all",
};

function m(arm) { return modelByArm[arm] || {}; }
function s(arm) { return summaryByArm[arm] || {}; }
function visibleArms() {
  return D.models
    .map((x) => x.arm)
    .filter((arm) => {
      if (!state.models.has(arm)) return false;
      if (state.cohort !== "all" && m(arm).cohort !== state.cohort) return false;
      return Boolean(summaryByArm[arm]);
    });
}

function fmt(v, d = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(d);
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const PLOT_CFG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] };

function baseLayout(title, xTitle, yTitle) {
  return {
    title: { text: title, font: { size: 14, color: "#0f172a" }, x: 0, xanchor: "left" },
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff",
    font: { family: "-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif", size: 12, color: "#1e293b" },
    margin: { l: 62, r: 22, t: 42, b: 52 },
    hoverlabel: { bgcolor: "#ffffff", bordercolor: "#cbd5e1", font: { size: 12 } },
    legend: { orientation: "h", y: 1.13, x: 0, bgcolor: "rgba(0,0,0,0)" },
    xaxis: { title: { text: xTitle }, showgrid: true, gridcolor: "#eef2f6", zeroline: false, automargin: true },
    yaxis: { title: { text: yTitle }, showgrid: true, gridcolor: "#eef2f6", zeroline: false, automargin: true },
  };
}

function buildShell() {
  const navItems = [
    ["Overview & Pareto", "overview"],
    ["MLPerf Inference", "mlperf"],
    ["Batch Scaling (1..8)", "batch"],
    ["Workload Shapes", "shape"],
    ["HBM2e & Power", "resources"],
    ["BF16 vs NF4 Precision", "precision"],
    ["16-Task Capability", "capability"],
    ["Task Explorer", "explorer"],
    ["Raw Data & Provenance", "data"],
  ];

  const chips = D.models.map((mm) =>
    `<button type="button" class="chip ${mm.is_reference ? "ref" : ""}" data-arm="${esc(mm.arm)}" aria-pressed="true">` +
    `<span class="dot" style="background:${esc(mm.color)}"></span>${esc(mm.display_name)}</button>`
  ).join("");

  const cohortOpts = [
    `<option value="all">All Deployments (${D.models.length})</option>`,
    ...Object.entries(D.cohorts || {}).map(([k, v]) => `<option value="${esc(k)}">${esc(v.title || k)}</option>`),
  ].join("");

  const hw = D.meta.hardware || {};
  const sw = D.meta.software || {};
  const bestCap = [...D.summaries].sort((a, b) => (b.tasks_recovered_pct - a.tasks_recovered_pct) || (b.bs8_output_tps - a.bs8_output_tps))[0] || {};
  const bestTps = [...D.summaries].sort((a, b) => b.bs8_output_tps - a.bs8_output_tps)[0] || {};

  document.getElementById("app").innerHTML = `
  <div class="sticky-header">
    <div class="topbar">
      <h1>NVIDIA A100 (80GB) &middot; 32B&ndash;72B Open-Weight LLM Benchmark</h1>
      <nav>${navItems.map(([t, id]) => `<a href="#${id}">${t}</a>`).join("")}</nav>
    </div>
  </div>
  <main>
    <section id="hero" style="padding-top:1.1rem;">
      <div class="home-lead">
        <div>
          <p class="home-kicker">DEDICATED FEATURE/A100 BRANCH &middot; ${esc(hw.gpu_name || "NVIDIA A100-SXM4-80GB")} (${fmt((hw.vram_total_mib || 81920) / 1024, 0)} GiB HBM2e)</p>
          <h2 style="font-size:clamp(1.65rem,3.3vw,2.45rem);line-height:1.15;margin:0.35rem 0 0.75rem;">Scaling Open-Weight Evaluation from 32B Specialists to 72B Flagships</h2>
          <p style="margin:0 0 0.75rem;color:#dbeafe;">
            With 80 GiB of HBM2e memory and Ampere bfloat16 Tensor Cores, consumer 6&ndash;24 GiB ceilings disappear.
            This benchmark compares <strong>32.8B to 72.7B</strong> open-weight models head-to-head across
            batch concurrency (1&ndash;8), context/generation shapes (up to 2,048 prefill tokens), NVML power &amp; energy telemetry,
            native <strong>16-bit BF16 vs 4-bit NF4</strong> precision, and <strong>16 verifiable multi-domain tasks</strong>.
          </p>
          <p style="margin:0;font-size:0.84rem;color:#a7dfd1;">
            Stack: PyTorch ${esc(sw.torch || "")} &middot; CUDA ${esc(sw.cuda || "")} &middot;
            Transformers ${esc(sw.transformers || "")} &middot; BitsAndBytes ${esc(sw.bitsandbytes || "")} &middot;
            ${esc(sw.attention_backend || "Flash SDPA")}
          </p>
        </div>
        <div style="background:rgba(255,255,255,0.07);border:1px solid rgba(255,255,255,0.16);border-radius:10px;padding:1rem 1.15rem;align-self:center;">
          <div style="font-size:0.76rem;text-transform:uppercase;letter-spacing:0.06em;color:#a7dfd1;margin-bottom:0.45rem;">Measured A100 Highlights</div>
          <div style="margin-bottom:0.65rem;">
            <div style="font-size:1.35rem;font-weight:700;color:#fff;">${esc(bestCap.display_name || "—")}</div>
            <div style="font-size:0.83rem;color:#e2e8f0;">Top 16-Task Capability: <strong>${fmt(bestCap.tasks_recovered_pct, 1)}%</strong> (${bestCap.tasks_recovered_pass || 0}/${bestCap.tasks_total || 16}) at ${fmt((bestCap.bs1_peak_vram_mib || 0) / 1024, 1)} GiB</div>
          </div>
          <div style="margin-bottom:0.65rem;">
            <div style="font-size:1.2rem;font-weight:700;color:#fff;">${fmt(bestTps.bs8_output_tps, 1)} tok/s @ Batch=8</div>
            <div style="font-size:0.83rem;color:#e2e8f0;">Peak Concurrent Throughput: <strong>${esc(bestTps.display_name || "—")}</strong> (${fmt(bestTps.batch_scaling_factor, 2)}&times; over Batch=1)</div>
          </div>
          <div style="font-size:0.8rem;color:#cbd5e1;">
            ${D.summaries.length} deployments (${fmt(Math.min(...D.models.map((x) => x.params_b)), 1)}B&ndash;${fmt(Math.max(...D.models.map((x) => x.params_b)), 1)}B) &middot; 100% live NVML hardware measurements
          </div>
        </div>
      </div>
    </section>

    <div class="filterbar" role="group" aria-label="Model filters" style="margin-top:1rem;border:1px solid var(--border);border-radius:8px;">
      <span><label for="f-cohort">Cohort</label>
        <select id="f-cohort">${cohortOpts}</select>
      </span>
      <span><label>Deployments</label></span>
      <div class="modelchips">${chips}</div>
      <button id="f-reset" type="button">Reset Filters</button>
    </div>

    <section id="overview">
      <h2>1. Deployment Scorecard &amp; Pareto Trade-offs</h2>
      <p class="note">Every metric is measured directly on ${esc(hw.gpu_name || "NVIDIA A100-SXM4-80GB")}. Dashed card marks the unquantized 16-bit BF16 reference deployment (~62+ GiB HBM2e).</p>
      <div id="overview-cards" class="cards" style="margin-bottom:1.1rem;"></div>
      <div class="grid2">
        <div id="chart-pareto-vram" class="chart"></div>
        <div id="chart-pareto-speed" class="chart"></div>
      </div>
    </section>

    <section id="mlperf">
      <h2>2. Official MLPerf Inference (<code>mlcommons-loadgen 6.0</code>)</h2>
      <p class="note">Executed via official MLCommons C++ LoadGen bindings (<code>Offline</code> coalesced batching, <code>SingleStream</code> sequential token latency, and <code>Server</code> Poisson open-loop arrivals with <code>FirstTokenComplete</code> TTFT &amp; TPOT tracking).</p>
      <div class="grid2">
        <div id="chart-mlperf-tps" class="chart"></div>
        <div id="chart-mlperf-lat" class="chart"></div>
      </div>
      <div id="mlperf-table-wrap" class="datatable-wrap" style="margin-top:0.85rem;"></div>
    </section>

    <section id="batch">
      <h2>3. Batch Concurrency Scaling (Batch Size 1 &rarr; 8)</h2>
      <p class="note">Controlled token lengths (ISL = ${D.config.batch_capacity.isl || 128}, exact OSL = ${D.config.batch_capacity.osl || 128}). On 80 GiB HBM2e, even 70B&ndash;72B NF4 and 32B BF16 models execute concurrent batches without CPU offload.</p>
      <div class="grid2">
        <div id="chart-batch-tps" class="chart"></div>
        <div id="chart-batch-decode" class="chart"></div>
        <div id="chart-batch-ttft" class="chart"></div>
        <div id="chart-batch-itl" class="chart"></div>
      </div>
    </section>

    <section id="shape">
      <h2>4. Context &amp; Workload Shape Analysis</h2>
      <p class="note">Separates Ampere Tensor Core prefill scaling (up to 2,048 input tokens) from memory-bandwidth-bound autoregressive generation (up to 384 output tokens).</p>
      <div class="filterline">
        <label for="f-shape-metric">Metric:</label>
        <select id="f-shape-metric">
          <option value="prefill_tps_mean">Prefill Throughput (input tok/s)</option>
          <option value="ttft_ms_mean">Time To First Token — TTFT (ms)</option>
          <option value="stream_decode_tps_mean">Steady-State Decode Speed (tok/s)</option>
          <option value="output_tps_mean">End-to-End Output Throughput (tok/s)</option>
          <option value="j_per_output_token">GPU Energy per Output Token (J/tok)</option>
        </select>
      </div>
      <div class="grid2">
        <div id="chart-shape-main" class="chart"></div>
        <div id="chart-shape-vram" class="chart"></div>
      </div>
    </section>

    <section id="resources">
      <h2>5. HBM2e Memory Footprint, Thermal &amp; Power Efficiency</h2>
      <p class="note">Sampled at 10 Hz via NVML during active inference windows. Energy per output token integrates instantaneous board power (W) over generation time.</p>
      <div class="grid2">
        <div id="chart-res-vram" class="chart"></div>
        <div id="chart-res-energy" class="chart"></div>
      </div>
    </section>

    <section id="precision">
      <h2>6. Precision Study: 4-bit NF4 vs Native 16-bit BF16 on Qwen2.5-32B-Instruct</h2>
      <p class="note">Same checkpoint (<code>Qwen/Qwen2.5-32B-Instruct</code>, 32.76B params) evaluated in BitsAndBytes 4-bit NF4 versus unquantized native <code>torch.bfloat16</code> on the 80 GiB A100.</p>
      <div id="precision-table-wrap" class="datatable-wrap" style="margin-bottom:0.9rem;"></div>
      <div class="grid2">
        <div id="chart-prec-tps" class="chart"></div>
        <div id="chart-prec-vram" class="chart"></div>
      </div>
    </section>

    <section id="capability">
      <h2>7. Multi-Domain Capability Evaluation (16 Verifiable Tasks)</h2>
      <p class="note">Deterministic greedy decoding across four domains: Bilingual JSON Schema Extraction (EN/ZH), Unit-Tested Python Engineering, Mathematical Reasoning, and Strict Structural Constraints. Compares strict raw adherence vs adapter recovery (stripping Markdown fences and <code>&lt;think&gt;</code> traces).</p>
      <div class="grid2">
        <div id="chart-cap-domains" class="chart"></div>
        <div id="chart-cap-recovery" class="chart"></div>
      </div>
    </section>

    <section id="explorer">
      <h2>8. Per-Task Verdict &amp; Latency Explorer</h2>
      <div class="filterline">
        <label for="f-task-cat">Domain:</label>
        <select id="f-task-cat">
          <option value="all">All 4 Domains (16 tasks)</option>
          <option value="json_extraction">Bilingual JSON Extraction</option>
          <option value="code_generation">Executable Python Coding</option>
          <option value="math_reasoning">Mathematical Reasoning</option>
          <option value="instruction_following">Strict Instruction Constraints</option>
        </select>
        <label for="f-task-model">Deployment:</label>
        <select id="f-task-model">
          <option value="all">All Deployments</option>
          ${D.models.map((mm) => `<option value="${esc(mm.arm)}">${esc(mm.display_name)}</option>`).join("")}
        </select>
      </div>
      <div id="explorer-table" class="datatable-wrap"></div>
    </section>

    <section id="data">
      <h2>9. Machine-Readable Summary Table &amp; Provenance</h2>
      <div id="summary-table" class="datatable-wrap" style="margin-bottom:1rem;"></div>
      <pre id="provenance-box" style="background:#f8fafc;border:1px solid var(--border);border-radius:8px;padding:0.85rem;font-size:0.78rem;overflow-x:auto;"></pre>
    </section>

    <footer>
      NVIDIA A100-SXM4-80GB Benchmark (<code>feature/A100</code>) &middot; Generated from <code>results/current/a100-80gb/</code> &middot;
      Plotly ${esc(D.meta.plotly_version)} &middot; All numbers measured directly on live hardware.
    </footer>
  </main>`;

  const header = document.querySelector(".sticky-header");
  const topbar = header.querySelector(".topbar");
  const ro = new ResizeObserver(() => {
    document.documentElement.style.setProperty("--sticky-header-height", (topbar.offsetHeight + 8) + "px");
  });
  ro.observe(topbar);

  document.getElementById("f-cohort").addEventListener("change", (e) => {
    state.cohort = e.target.value;
    refresh();
  });
  document.getElementById("f-shape-metric").addEventListener("change", (e) => {
    state.shapeMetric = e.target.value;
    renderShape();
  });
  document.getElementById("f-task-cat").addEventListener("change", (e) => {
    state.taskCategory = e.target.value;
    renderExplorer();
  });
  document.getElementById("f-task-model").addEventListener("change", (e) => {
    state.taskModel = e.target.value;
    renderExplorer();
  });
  document.getElementById("f-reset").addEventListener("click", () => {
    state.cohort = "all";
    state.models = new Set(D.models.map((x) => x.arm));
    document.getElementById("f-cohort").value = "all";
    document.querySelectorAll(".chip").forEach((c) => {
      c.classList.remove("off");
      c.setAttribute("aria-pressed", "true");
    });
    refresh();
  });
  document.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const arm = btn.dataset.arm;
      if (state.models.has(arm)) {
        if (state.models.size === 1) return;
        state.models.delete(arm);
        btn.classList.add("off");
        btn.setAttribute("aria-pressed", "false");
      } else {
        state.models.add(arm);
        btn.classList.remove("off");
        btn.setAttribute("aria-pressed", "true");
      }
      refresh();
    });
  });
}

function renderOverview() {
  const arms = visibleArms();
  document.getElementById("overview-cards").innerHTML = arms.map((arm) => {
    const mm = m(arm);
    const ss = s(arm);
    return `
      <div class="card ${mm.is_reference ? "ref" : ""}">
        <h3>
          <span class="dot" style="width:10px;height:10px;border-radius:50%;display:inline-block;background:${esc(mm.color)};margin-right:6px;"></span>
          ${esc(mm.display_name)}
          ${mm.is_reference ? '<span class="badge">BF16 REF</span>' : ""}
        </h3>
        <div class="row"><span class="k">Parameters / Quant</span><span><strong>${fmt(mm.params_b, 1)}B</strong> &middot; ${esc(mm.quantization)}</span></div>
        <div class="row"><span class="k">Specialization</span><span>${esc(mm.specialization)}</span></div>
        <div class="row"><span class="k">Peak VRAM (BS=1 / BS=8)</span><span>${fmt(ss.bs1_peak_vram_mib / 1024, 1)} / ${fmt(ss.bs8_peak_vram_mib / 1024, 1)} GiB</span></div>
        <div class="row"><span class="k">Decode Speed (BS=1)</span><span><strong>${fmt(ss.bs1_decode_tps, 1)}</strong> tok/s</span></div>
        <div class="row"><span class="k">Batch=8 Throughput</span><span><strong>${fmt(ss.bs8_output_tps, 1)}</strong> tok/s (${fmt(ss.batch_scaling_factor, 2)}&times;)</span></div>
        <div class="row"><span class="k">16-Task Pass (Rec / Strict)</span><span><strong>${fmt(ss.tasks_recovered_pct, 1)}%</strong> / ${fmt(ss.tasks_strict_pct, 1)}%</span></div>
      </div>`;
  }).join("");

  const tracesVram = arms.map((arm) => {
    const mm = m(arm);
    const ss = s(arm);
    return {
      x: [ss.bs1_peak_vram_mib / 1024],
      y: [ss.tasks_recovered_pct],
      text: [mm.display_name],
      textposition: "top center",
      mode: "markers+text",
      name: mm.display_name,
      marker: { size: 14, color: mm.color, symbol: mm.is_reference ? "diamond" : "circle" },
      hovertemplate: `<b>${esc(mm.display_name)}</b><br>Peak VRAM (BS=1): %{x:.2f} GiB<br>Capability: %{y:.1f}%<extra></extra>`,
    };
  });
  const lay1 = baseLayout("Capability Pass Rate vs Peak HBM2e Memory", "Peak VRAM at Batch=1 (GiB)", "16-Task Recovered Pass Rate (%)");
  lay1.yaxis.range = [0, 108];
  lay1.xaxis.range = [10, 84];
  lay1.shapes = [24, 48, 80].map((g) => ({
    type: "line", x0: g, x1: g, y0: 0, y1: 105,
    line: { color: "#94a3b8", width: 1, dash: "dot" },
  }));
  Plotly.react("chart-pareto-vram", tracesVram, lay1, PLOT_CFG);

  const tracesSpeed = arms.map((arm) => {
    const mm = m(arm);
    const ss = s(arm);
    return {
      x: [ss.bs8_output_tps],
      y: [ss.tasks_recovered_pct],
      text: [mm.display_name],
      textposition: "top center",
      mode: "markers+text",
      name: mm.display_name,
      marker: { size: 14, color: mm.color, symbol: mm.is_reference ? "diamond" : "circle" },
      hovertemplate: `<b>${esc(mm.display_name)}</b><br>Batch=8 Throughput: %{x:.1f} tok/s<br>Capability: %{y:.1f}%<extra></extra>`,
    };
  });
  const lay2 = baseLayout("Capability Pass Rate vs Concurrent Batch=8 Throughput", "Batch=8 Aggregate Output Throughput (tok/s)", "16-Task Recovered Pass Rate (%)");
  lay2.yaxis.range = [0, 108];
  Plotly.react("chart-pareto-speed", tracesSpeed, lay2, PLOT_CFG);
}

function renderBatch() {
  const arms = visibleArms();
  const rows = D.batch_capacity.aggregate;

  function makeSeries(field, yLabel, title, divId) {
    const traces = arms.map((arm) => {
      const mm = m(arm);
      const sub = rows.filter((r) => r.arm === arm).sort((a, b) => a.batch_size - b.batch_size);
      return {
        x: sub.map((r) => r.batch_size),
        y: sub.map((r) => r[field]),
        mode: "lines+markers",
        name: mm.display_name,
        line: { color: mm.color, width: 2.3, dash: mm.is_reference ? "dash" : "solid" },
        marker: { size: 8, color: mm.color },
      };
    });
    const lay = baseLayout(title, "Batch Size (ISL=128, OSL=128)", yLabel);
    lay.xaxis.tickvals = [1, 2, 4, 8];
    Plotly.react(divId, traces, lay, PLOT_CFG);
  }

  makeSeries("output_tps_mean", "Tokens / sec", "Aggregate Output Throughput vs Batch Size", "chart-batch-tps");
  makeSeries("stream_decode_tps_mean", "Tokens / sec / stream", "Per-Stream Decode Throughput vs Batch Size", "chart-batch-decode");
  makeSeries("ttft_ms_mean", "TTFT (ms)", "Time To First Token (TTFT) vs Batch Size", "chart-batch-ttft");
  makeSeries("itl_ms_mean", "ITL (ms / token)", "Inter-Token Decode Latency (ITL) vs Batch Size", "chart-batch-itl");
}

function renderShape() {
  const arms = visibleArms();
  const order = D.config.shape_order;
  const profiles = D.config.shape_profiles;
  const xLabels = order.map((k) => (profiles[k] && profiles[k].label) ? profiles[k].label : k);
  const metricMeta = {
    prefill_tps_mean: ["Prefill Throughput (input tok/s)", "Prefill Speed Across Context & Output Shapes"],
    ttft_ms_mean: ["TTFT (ms)", "Prefill Time To First Token Across Shapes"],
    stream_decode_tps_mean: ["Decode Speed (tok/s)", "Steady-State Autoregressive Decode Speed"],
    output_tps_mean: ["End-to-End Output Throughput (tok/s)", "End-to-End Output Throughput Across Shapes"],
    j_per_output_token: ["Energy (Joules / output tok)", "Measured GPU Energy Cost per Output Token"],
  }[state.shapeMetric];

  const tracesMain = arms.map((arm) => {
    const mm = m(arm);
    const byP = {};
    D.shape.aggregate.filter((r) => r.arm === arm).forEach((r) => { byP[r.profile] = r; });
    return {
      x: xLabels,
      y: order.map((p) => (byP[p] ? byP[p][state.shapeMetric] : null)),
      type: "bar",
      name: mm.display_name,
      marker: { color: mm.color },
    };
  });
  const lay1 = baseLayout(metricMeta[1], "Workload Shape Profile", metricMeta[0]);
  lay1.barmode = "group";
  Plotly.react("chart-shape-main", tracesMain, lay1, PLOT_CFG);

  const tracesVram = arms.map((arm) => {
    const mm = m(arm);
    const byP = {};
    D.shape.aggregate.filter((r) => r.arm === arm).forEach((r) => { byP[r.profile] = r; });
    return {
      x: xLabels,
      y: order.map((p) => (byP[p] ? byP[p].peak_vram_mib / 1024 : null)),
      type: "bar",
      name: mm.display_name,
      marker: { color: mm.color },
    };
  });
  const lay2 = baseLayout("Peak HBM2e Memory Across Context Shapes", "Workload Shape Profile", "Peak VRAM (GiB)");
  lay2.barmode = "group";
  Plotly.react("chart-shape-vram", tracesVram, lay2, PLOT_CFG);
}

function renderResources() {
  const arms = visibleArms();
  const names = arms.map((a) => m(a).display_name);

  const tr1 = {
    x: names,
    y: arms.map((a) => s(a).resident_vram_mib / 1024),
    type: "bar",
    name: "Resident Weights (GiB)",
    marker: { color: "#64748b" },
  };
  const tr2 = {
    x: names,
    y: arms.map((a) => s(a).bs8_peak_vram_mib / 1024),
    type: "bar",
    name: "Batch=8 Peak VRAM (GiB)",
    marker: { color: arms.map((a) => m(a).color) },
  };
  const lay1 = baseLayout("Resident Weights vs Batch=8 Peak HBM2e Footprint (80 GiB Ceiling)", "Deployment", "HBM2e Memory (GiB)");
  lay1.barmode = "group";
  lay1.yaxis.range = [0, 85];
  lay1.shapes = [{ type: "line", x0: -0.5, x1: names.length - 0.5, y0: 80, y1: 80, line: { color: "#dc2626", width: 1.5, dash: "dash" } }];
  Plotly.react("chart-res-vram", [tr1, tr2], lay1, PLOT_CFG);

  const bs1Map = {};
  const bs8Map = {};
  D.batch_capacity.aggregate.forEach((r) => {
    if (r.batch_size === 1) bs1Map[r.arm] = r;
    if (r.batch_size === 8) bs8Map[r.arm] = r;
  });
  const e1 = {
    x: names,
    y: arms.map((a) => (bs1Map[a] ? bs1Map[a].j_per_output_token : null)),
    type: "bar",
    name: "Batch=1 (J/tok)",
    marker: { color: "#94a3b8" },
  };
  const e8 = {
    x: names,
    y: arms.map((a) => (bs8Map[a] ? bs8Map[a].j_per_output_token : null)),
    type: "bar",
    name: "Batch=8 (J/tok)",
    marker: { color: arms.map((a) => m(a).color) },
  };
  const lay2 = baseLayout("Amortized GPU Energy per Output Token: Batch=1 vs Batch=8", "Deployment", "Joules / Output Token (lower is better)");
  lay2.barmode = "group";
  Plotly.react("chart-res-energy", [e1, e8], lay2, PLOT_CFG);
}

function renderPrecision() {
  const wrap = document.getElementById("precision-table-wrap");
  if (!summaryByArm.qwen25_32b || !summaryByArm.qwen25_32b_bf16) {
    wrap.innerHTML = `<p class="note">Precision pair (<code>qwen25_32b</code> &amp; <code>qwen25_32b_bf16</code>) pending completion.</p>`;
    return;
  }
  const nf4 = summaryByArm.qwen25_32b;
  const bf16 = summaryByArm.qwen25_32b_bf16;
  wrap.innerHTML = `
    <table class="datatable">
      <thead>
        <tr>
          <th>Deployment Arm</th><th>Precision</th><th>Cold Load (s)</th>
          <th>Resident VRAM (GiB)</th><th>Batch=1 Peak (GiB)</th><th>Batch=8 Peak (GiB)</th>
          <th>BS=1 Decode (tok/s)</th><th>BS=8 Output (tok/s)</th><th>16-Task Strict</th><th>16-Task Recovered</th>
        </tr>
      </thead>
      <tbody>
        ${[nf4, bf16].map((r) => `
          <tr>
            <td><strong>${esc(r.display_name)}</strong></td>
            <td>${esc(r.quantization)} (${esc(r.compute_dtype)})</td>
            <td>${fmt(r.load_time_s, 1)}s</td>
            <td>${fmt(r.resident_vram_mib / 1024, 2)}</td>
            <td>${fmt(r.bs1_peak_vram_mib / 1024, 2)}</td>
            <td>${fmt(r.bs8_peak_vram_mib / 1024, 2)}</td>
            <td><strong>${fmt(r.bs1_decode_tps, 2)}</strong></td>
            <td><strong>${fmt(r.bs8_output_tps, 2)}</strong></td>
            <td>${fmt(r.tasks_strict_pct, 1)}% (${r.tasks_strict_pass}/${r.tasks_total})</td>
            <td><strong>${fmt(r.tasks_recovered_pct, 1)}%</strong> (${r.tasks_recovered_pass}/${r.tasks_total})</td>
          </tr>`).join("")}
      </tbody>
    </table>`;

  const pairArms = ["qwen25_32b", "qwen25_32b_bf16"];
  const tTraces = pairArms.map((arm) => {
    const mm = m(arm);
    const sub = D.batch_capacity.aggregate.filter((r) => r.arm === arm).sort((a, b) => a.batch_size - b.batch_size);
    return {
      x: sub.map((r) => `Batch ${r.batch_size}`),
      y: sub.map((r) => r.output_tps_mean),
      type: "bar",
      name: mm.display_name,
      marker: { color: mm.color },
    };
  });
  const layT = baseLayout("Qwen2.5-32B Throughput: 4-bit NF4 vs Native 16-bit BF16", "Batch Concurrency", "Aggregate Output Throughput (tok/s)");
  layT.barmode = "group";
  Plotly.react("chart-prec-tps", tTraces, layT, PLOT_CFG);

  const vTraces = pairArms.map((arm) => {
    const mm = m(arm);
    const sub = D.batch_capacity.aggregate.filter((r) => r.arm === arm).sort((a, b) => a.batch_size - b.batch_size);
    return {
      x: sub.map((r) => `Batch ${r.batch_size}`),
      y: sub.map((r) => r.peak_vram_mib / 1024),
      type: "bar",
      name: mm.display_name,
      marker: { color: mm.color },
    };
  });
  const layV = baseLayout("Qwen2.5-32B HBM2e Memory: 4-bit NF4 vs Native 16-bit BF16", "Batch Concurrency", "Peak HBM2e Memory (GiB)");
  layV.barmode = "group";
  layV.yaxis.range = [0, 84];
  Plotly.react("chart-prec-vram", vTraces, layV, PLOT_CFG);
}

function renderCapability() {
  const arms = visibleArms();
  const cats = [
    ["json_extraction", "Bilingual JSON"],
    ["code_generation", "Python Coding"],
    ["math_reasoning", "Math Reasoning"],
    ["instruction_following", "Strict Constraints"],
  ];

  const domainTraces = arms.map((arm) => {
    const mm = m(arm);
    const byC = {};
    D.tasks.summary.filter((r) => r.arm === arm).forEach((r) => { byC[r.category] = r; });
    return {
      x: cats.map((c) => c[1]),
      y: cats.map((c) => (byC[c[0]] ? byC[c[0]].recovered_pct : 0)),
      type: "bar",
      name: mm.display_name,
      marker: { color: mm.color },
    };
  });
  const lay1 = baseLayout("Domain Accuracy Breakdown (Recovered Pass Rate %)", "Capability Domain", "Pass Rate (%)");
  lay1.barmode = "group";
  lay1.yaxis.range = [0, 108];
  Plotly.react("chart-cap-domains", domainTraces, lay1, PLOT_CFG);

  const names = arms.map((a) => m(a).display_name);
  const trStrict = {
    x: names,
    y: arms.map((a) => s(a).tasks_strict_pct),
    type: "bar",
    name: "Strict Raw Output",
    marker: { color: "#94a3b8" },
  };
  const trRec = {
    x: names,
    y: arms.map((a) => s(a).tasks_recovered_pct),
    type: "bar",
    name: "Recovered (Fence / <think> Stripped)",
    marker: { color: arms.map((a) => m(a).color) },
  };
  const lay2 = baseLayout("Contract Sensitivity: Strict Raw Output vs Adapter Recovery", "Deployment", "Overall 16-Task Pass Rate (%)");
  lay2.barmode = "group";
  lay2.yaxis.range = [0, 108];
  Plotly.react("chart-cap-recovery", [trStrict, trRec], lay2, PLOT_CFG);
}

function renderExplorer() {
  const rows = D.tasks.details.filter((r) => {
    if (state.taskCategory !== "all" && r.category !== state.taskCategory) return false;
    if (state.taskModel !== "all" && r.arm !== state.taskModel) return false;
    return state.models.has(r.arm);
  });
  document.getElementById("explorer-table").innerHTML = `
    <table class="datatable">
      <thead>
        <tr>
          <th>Deployment</th><th>Task ID</th><th>Domain</th><th>Task Title</th>
          <th>Strict</th><th>Recovered</th><th>&lt;think&gt;</th>
          <th>In / Out Toks</th><th>TTFT (ms)</th><th>Latency (s)</th><th>Speed (tok/s)</th><th>Verifier Note</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map((r) => `
          <tr>
            <td><strong>${esc(m(r.arm).display_name || r.arm)}</strong></td>
            <td><code>${esc(r.task_id)}</code></td>
            <td>${esc(r.category)}</td>
            <td style="text-align:left;">${esc(r.title)}</td>
            <td class="${r.strict_pass ? "st-PASS" : "st-FAIL"}">${r.strict_pass ? "PASS" : "FAIL"}</td>
            <td class="${r.recovered_pass ? "st-PASS" : "st-FAIL"}">${r.recovered_pass ? "PASS" : "FAIL"}</td>
            <td>${r.emitted_thinking ? "Yes" : "No"}</td>
            <td>${r.input_tokens} / ${r.output_tokens}</td>
            <td>${fmt(r.ttft_ms, 1)}</td>
            <td>${fmt(r.latency_s, 2)}s</td>
            <td>${fmt(r.output_tps, 1)}</td>
            <td style="text-align:left;"><code>${esc(r.note)}</code></td>
          </tr>`).join("")}
      </tbody>
    </table>`;
}

function renderDataAndProvenance() {
  const arms = visibleArms();
  document.getElementById("summary-table").innerHTML = `
    <table class="datatable">
      <thead>
        <tr>
          <th>Deployment</th><th>Upstream Repo</th><th>Params</th><th>Quant</th>
          <th>Load (s)</th><th>BS=1 VRAM (MiB)</th><th>BS=8 VRAM (MiB)</th>
          <th>BS=1 TTFT (ms)</th><th>BS=1 Decode (tok/s)</th><th>BS=8 Output (tok/s)</th>
          <th>Strict (%)</th><th>Recovered (%)</th>
        </tr>
      </thead>
      <tbody>
        ${arms.map((arm) => {
          const ss = s(arm);
          return `
            <tr>
              <td><strong>${esc(ss.display_name)}</strong></td>
              <td style="text-align:left;"><code>${esc(ss.upstream_repo)}</code></td>
              <td>${fmt(ss.params_b, 2)}B</td>
              <td>${esc(ss.quantization)}</td>
              <td>${fmt(ss.load_time_s, 1)}</td>
              <td>${fmt(ss.bs1_peak_vram_mib, 0)}</td>
              <td>${fmt(ss.bs8_peak_vram_mib, 0)}</td>
              <td>${fmt(ss.bs1_ttft_ms, 1)}</td>
              <td>${fmt(ss.bs1_decode_tps, 2)}</td>
              <td><strong>${fmt(ss.bs8_output_tps, 2)}</strong></td>
              <td>${fmt(ss.tasks_strict_pct, 1)}%</td>
              <td><strong>${fmt(ss.tasks_recovered_pct, 1)}%</strong></td>
            </tr>`;
        }).join("")}
      </tbody>
    </table>`;

  document.getElementById("provenance-box").textContent = JSON.stringify(D.meta, null, 2);
}

function renderMlperf() {
  const arms = visibleArms();
  const rows = ((D.mlperf && D.mlperf.scenarios) || []).filter((r) => arms.includes(r.arm));
  const wrap = document.getElementById("mlperf-table-wrap");
  if (!rows.length) {
    wrap.innerHTML = `<p class="note">MLPerf LoadGen scenario rows will appear once completed.</p>`;
    return;
  }

  const scenDefs = [
    ["Offline", "#0072B2"],
    ["Server", "#009E73"],
    ["SingleStream", "#E69F00"],
  ];
  const tpsTraces = scenDefs.map(([sc, col]) => ({
    x: arms.map((a) => m(a).display_name),
    y: arms.map((a) => {
      const hit = rows.find((r) => r.arm === a && r.scenario === sc);
      return hit ? hit.tokens_per_sec : null;
    }),
    type: "bar",
    name: `MLPerf ${sc}`,
    marker: { color: col },
  }));
  const lay1 = baseLayout("MLPerf LoadGen Token Throughput by Scenario", "Deployment", "Tokens / sec");
  lay1.barmode = "group";
  Plotly.react("chart-mlperf-tps", tpsTraces, lay1, PLOT_CFG);

  const latTraces = [
    {
      x: arms.map((a) => m(a).display_name),
      y: arms.map((a) => (rows.find((r) => r.arm === a && r.scenario === "SingleStream") || {}).ttft_p90_ms ?? null),
      type: "bar",
      name: "SingleStream p90 TTFT (ms)",
      marker: { color: "#7542A8" },
    },
    {
      x: arms.map((a) => m(a).display_name),
      y: arms.map((a) => (rows.find((r) => r.arm === a && r.scenario === "Server") || {}).ttft_p90_ms ?? null),
      type: "bar",
      name: "Server p90 TTFT (ms)",
      marker: { color: "#56B4E9" },
    },
    {
      x: arms.map((a) => m(a).display_name),
      y: arms.map((a) => (rows.find((r) => r.arm === a && r.scenario === "SingleStream") || {}).tpot_p90_ms ?? null),
      type: "bar",
      name: "SingleStream p90 TPOT (ms/tok)",
      marker: { color: "#D55E00" },
    },
  ];
  const lay2 = baseLayout("MLPerf p90 First-Token (TTFT) & Per-Token (TPOT) Latencies", "Deployment", "Latency (ms)");
  lay2.barmode = "group";
  Plotly.react("chart-mlperf-lat", latTraces, lay2, PLOT_CFG);

  wrap.innerHTML = `
    <table class="datatable">
      <thead>
        <tr>
          <th>Deployment</th><th>Scenario</th><th>Queries</th><th>Tokens/s</th><th>Samples/s</th>
          <th>p90 E2E (ms)</th><th>p90 TTFT (ms)</th><th>p90 TPOT (ms)</th>
          <th>TTFT SLO (&le;2s)</th><th>TPOT SLO (&le;200ms)</th><th>Peak VRAM (GiB)</th><th>Avg Power (W)</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map((r) => `
          <tr>
            <td><strong>${esc(m(r.arm).display_name || r.arm)}</strong></td>
            <td><code>${esc(r.scenario)}</code></td>
            <td>${r.queries}</td>
            <td><strong>${fmt(r.tokens_per_sec, 2)}</strong></td>
            <td>${fmt(r.samples_per_sec, 3)}</td>
            <td>${fmt(r.latency_p90_ms, 1)}</td>
            <td>${r.scenario === "Offline" ? "—" : fmt(r.ttft_p90_ms, 1)}</td>
            <td>${r.scenario === "Offline" ? "—" : fmt(r.tpot_p90_ms, 1)}</td>
            <td class="${r.slo_ttft_met ? "st-PASS" : "st-FAIL"}">${r.scenario === "Offline" ? "N/A" : (r.slo_ttft_met ? "MET" : "EXCEEDED")}</td>
            <td class="${r.slo_tpot_met ? "st-PASS" : "st-FAIL"}">${r.scenario === "Offline" ? "N/A" : (r.slo_tpot_met ? "MET" : "EXCEEDED")}</td>
            <td>${fmt(r.peak_vram_mib / 1024, 2)}</td>
            <td>${fmt(r.avg_power_w, 1)}</td>
          </tr>`).join("")}
      </tbody>
    </table>`;
}

function refresh() {
  renderOverview();
  renderMlperf();
  renderBatch();
  renderShape();
  renderResources();
  renderPrecision();
  renderCapability();
  renderExplorer();
  renderDataAndProvenance();
}

buildShell();
refresh();
