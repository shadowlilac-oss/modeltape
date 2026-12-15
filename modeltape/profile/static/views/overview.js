/* Tab 1: Overview Page — Hero KPIs, Goodput Breakdown, Step-Time Chart, Unified RAM, Diagnostics & Top-10 Ops */

import {
  boundBadgeHtml,
  escHtml,
  fmtBytes,
  fmtMs,
  fmtNum,
  getThemeColors,
  hideTooltip,
  precisionBadgeHtml,
  precLabel,
  showTooltip,
  spillBadgeHtml,
} from './format.js';

export function renderOverview(container, data, { onSelectTool, onSelectStep }) {
  const kpis = data.kpis || {};
  const model = data.model || {};
  const hw = data.hardware || {};
  const mem = data.memory_summary || {};
  const inp = data.input_summary || {};
  const diag = data.diagnostics || {};
  const breakdown = data.breakdown || [];
  const stepChart = data.step_chart || [];
  const topOps = data.top_ops || [];

  const usedGb = (mem.used_ram_bytes || 0) / (1024 ** 3);
  const totalGb = (mem.unified_ram_bytes || 128 * (1024 ** 3)) / (1024 ** 3);
  const freeGb = Math.max(0, totalGb - usedGb);
  const hfuDelta = Math.max(0, (kpis.hfu_pct || 0) - (kpis.mfu_pct || 0));

  const modeNote =
    data.mode === 'live_cuevent'
      ? 'Hardware cuEvent GPU Timestamps'
      : data.mode === 'recorded'
      ? 'Recorded Step Telemetry'
      : 'Static GB10 SM121A Analytical Model (no GPU required)';

  container.classList.remove('full-bleed');
  container.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">${escHtml(model.name || 'Model')} — Performance Overview</h1>
        <p class="page-subtitle">
          ${escHtml(hw.name || 'NVIDIA Grace-Blackwell GB10 (SM121A)')} &middot;
          ${escHtml(modeNote)} &middot;
          Step: <strong>${data.selected_step === 'all' ? `Average (${stepChart.length} step${stepChart.length === 1 ? '' : 's'})` : `Step ${data.selected_step}`}</strong>
        </p>
      </div>
      <div class="toolbar-group">
        ${precisionBadgeHtml(kpis.active_precision || 'nvfp4')}
        ${spillBadgeHtml(model.max_spill_bytes || 0)}
        <span class="chip chip-mode">CUDA Graph: ${model.cudagraph ? 'ON' : 'OFF'}</span>
      </div>
    </div>

    <!-- HERO KPI STRIP (FRONT AND CENTER) -->
    <section class="kpi-grid" aria-label="Hero performance KPIs">
      <div class="kpi-card" style="--kpi-accent:#0b57d0">
        <div class="kpi-label">
          <span>MFU %</span>
          <span class="mono">${escHtml(precLabel(kpis.active_precision))}</span>
        </div>
        <div class="kpi-value">${Number(kpis.mfu_pct || 0).toFixed(1)}%</div>
        <div class="kpi-sub">
          HFU: <strong class="mono">${Number(kpis.hfu_pct || 0).toFixed(1)}%</strong>
          ${hfuDelta > 0.1 ? `(+${hfuDelta.toFixed(1)}% @recompute)` : ''}<br>
          <span class="mono">${Number(kpis.achieved_model_tflops || 0).toFixed(1)} / ${Number(kpis.peak_tflops || 250).toFixed(0)} TFLOPS</span>
        </div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, kpis.mfu_pct || 0)}%"></div></div>
      </div>

      <div class="kpi-card" style="--kpi-accent:#188038">
        <div class="kpi-label">
          <span>Goodput %</span>
          <span>Useful</span>
        </div>
        <div class="kpi-value">${Number(kpis.goodput_pct || 0).toFixed(1)}%</div>
        <div class="kpi-sub">
          Non-pad useful compute share<br>
          Lost time: <strong class="mono">${Math.max(0, 100 - (kpis.goodput_pct || 0)).toFixed(1)}%</strong>
        </div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, kpis.goodput_pct || 0)}%"></div></div>
      </div>

      <div class="kpi-card" style="--kpi-accent:#e37400">
        <div class="kpi-label">
          <span>Memory BW</span>
          <span class="mono">${Number(kpis.bw_util_pct || 0).toFixed(1)}%</span>
        </div>
        <div class="kpi-value">${Number(kpis.achieved_bw_gbps || 0).toFixed(1)} <span style="font-size:15px;font-weight:500">GB/s</span></div>
        <div class="kpi-sub">
          of <strong class="mono">273 GB/s</strong> GB10 LPDDR5X<br>
          Roofline ridge: <span class="mono">${Math.round((kpis.peak_tflops || 250) * 1000 / 273)} FLOP/B</span>
        </div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, kpis.bw_util_pct || 0)}%"></div></div>
      </div>

      <div class="kpi-card" style="--kpi-accent:#00897b">
        <div class="kpi-label">
          <span>Throughput</span>
          <span class="mono">T=${model.seq_len || 0}</span>
        </div>
        <div class="kpi-value">${fmtNum(kpis.throughput_tok_s || 0)} <span style="font-size:14px;font-weight:500">tok/s</span></div>
        <div class="kpi-sub">
          Step time: <strong class="mono">${fmtMs(kpis.step_time_ms || 0)}</strong><br>
          Raw: <span class="mono">${fmtNum(kpis.raw_throughput_tok_s || 0)} tok/s</span>
        </div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, kpis.goodput_pct || 0)}%"></div></div>
      </div>

      <div class="kpi-card" style="--kpi-accent:#9334e6">
        <div class="kpi-label">
          <span>Packing Util</span>
          <span>Packer</span>
        </div>
        <div class="kpi-value">${Number(kpis.packing_util_pct || 100).toFixed(1)}%</div>
        <div class="kpi-sub">
          <span class="mono">${fmtNum(inp.tokens_real || model.seq_len || 0)} / ${fmtNum(inp.tokens_total || model.seq_len || 0)}</span> real toks<br>
          Padding slack: <span class="mono">${Math.max(0, 100 - (kpis.packing_util_pct || 100)).toFixed(2)}%</span>
        </div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, kpis.packing_util_pct || 100)}%"></div></div>
      </div>

      <div class="kpi-card" style="--kpi-accent:#00639b">
        <div class="kpi-label">
          <span>Unified RAM</span>
          <span class="mono">${Number(mem.ram_util_pct || 0).toFixed(1)}%</span>
        </div>
        <div class="kpi-value">${usedGb.toFixed(1)} <span style="font-size:14px;font-weight:500">/ ${totalGb.toFixed(0)} GB</span></div>
        <div class="kpi-sub">
          Free: <strong class="mono">${freeGb.toFixed(1)} GB</strong> &middot;
          Reuse: <strong class="mono">${Number(mem.reuse_ratio || 1).toFixed(2)}&times;</strong><br>
          Arena: <span class="mono">${fmtBytes(mem.arena_bytes || 0)}</span>
        </div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, mem.ram_util_pct || 0)}%"></div></div>
      </div>
    </section>

    <!-- GOODPUT & LOST-TIME 8-SEGMENT STACKED BREAKDOWN BAR -->
    <section class="card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Step-Time Goodput &amp; Lost-Time Breakdown (100% Wall-Clock Accounted)</h2>
          <span class="card-subtitle">Hover any segment for exact wall-clock ms and share of step time</span>
        </div>
        <span class="mono" style="font-weight:600">Total Step: ${fmtMs(kpis.step_time_ms || 0)}</span>
      </div>
      <div class="stacked-bar-track" id="goodput-bar">
        ${breakdown
          .filter((s) => s.pct > 0.01)
          .map(
            (s) => `
          <div class="stacked-seg" data-seg="${escHtml(s.key)}"
               style="width:${s.pct}%;background:${s.color}"
               data-label="${escHtml(s.label)}" data-ms="${s.ms}" data-pct="${s.pct}">
            ${s.pct >= 7.5 ? `${escHtml(s.label)} ${s.pct.toFixed(1)}%` : s.pct >= 4 ? `${s.pct.toFixed(0)}%` : ''}
          </div>`
          )
          .join('')}
      </div>
      <div class="legend-grid">
        ${breakdown
          .map(
            (s) => `
          <span class="legend-item">
            <span class="legend-dot" style="background:${s.color}"></span>
            <span>${escHtml(s.label)}</span>
            <span class="legend-val">${s.pct.toFixed(1)}% (${fmtMs(s.ms)})</span>
          </span>`
          )
          .join('')}
      </div>
    </section>

    <!-- XPROF 2-COLUMN MAIN GRID -->
    <div class="overview-grid">
      <!-- Left Column: Diagnostics + Run Environment -->
      <div class="col-stack">
        <section class="callout ${escHtml(diag.severity || 'info')}">
          <div class="callout-header">
            <span>Bottleneck Diagnostics</span>
            <span class="mono">${escHtml(diag.bottleneck || 'Compute-Bound')}</span>
          </div>
          <div class="callout-body">
            <p class="callout-headline">${escHtml(diag.headline || '')}</p>
            <div class="toolbar-group" style="margin-bottom:10px">
              <span class="badge badge-compute">Compute: ${diag.op_boundness_counts?.compute ?? 0}</span>
              <span class="badge badge-memory">Memory: ${diag.op_boundness_counts?.memory ?? 0}</span>
              <span class="badge badge-launch">Launch: ${diag.op_boundness_counts?.launch ?? 0}</span>
            </div>
            <div class="rec-list">
              ${(diag.recommendations || [])
                .map(
                  (r) => `
                <div class="rec-item ${escHtml(r.priority || 'info')}">
                  <div class="rec-title">${escHtml(r.title)}</div>
                  <div class="rec-detail">${escHtml(r.detail).replace(/`([^`]+)`/g, '<code class="mono">$1</code>')}</div>
                </div>`
                )
                .join('')}
            </div>
          </div>
        </section>

        <section class="card">
          <div class="card-header">
            <h2 class="card-title">GB10 SM121A Run Environment</h2>
          </div>
          <table class="kv-table">
            <tr><td>Device</td><td class="mono">${escHtml(hw.short_name || 'GB10 SM121A')} (${hw.num_sms || 48} SMs)</td></tr>
            <tr><td>Host CPU</td><td class="mono">${hw.grace_cpu_cores || 20}-Core Grace ARM</td></tr>
            <tr><td>Memory Ceiling</td><td class="mono">273 GB/s LPDDR5X &middot; 128 GB</td></tr>
            <tr><td>Active Peak</td><td class="mono">${Number(kpis.peak_tflops || 250).toFixed(0)} TFLOPS (${escHtml(precLabel(kpis.active_precision))})</td></tr>
            <tr><td>Model Parameters</td><td class="mono">${fmtNum(model.total_param_elements || 0)} (${model.num_params || 0} tensors)</td></tr>
            <tr><td>SSA Graph Nodes</td><td class="mono">${model.num_fwd_nodes || 0} fwd + ${model.num_recompute_nodes || 0} @rc + ${(model.num_bwd_nodes || 0) - (model.num_recompute_nodes || 0)} bwd</td></tr>
            <tr><td>Static Arena Reuse</td><td class="mono">${Number(mem.reuse_ratio || 1).toFixed(2)}&times; (${fmtBytes(mem.arena_bytes || 0)})</td></tr>
            <tr><td>0-Spill Gate</td><td>${spillBadgeHtml(model.max_spill_bytes || 0)}</td></tr>
            <tr><td>Frontend Compile</td><td class="mono">${Number(model.frontend_compile_ms || 0).toFixed(1)} ms</td></tr>
          </table>
        </section>
      </div>

      <!-- Right Column: Step-Time Stacked Bar Chart + Unified RAM Bar + Top-10 Ops -->
      <div class="col-stack">
        <section class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Step-Time Stacked Breakdown</h2>
              <span class="card-subtitle">Click any step bar to drill into that step's exact KPIs &amp; trace</span>
            </div>
            <button class="btn" id="btn-open-trace">Open Trace Viewer &rarr;</button>
          </div>
          <div id="step-chart-box" style="width:100%;height:215px;"></div>
        </section>

        <section class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">GB10 Unified RAM Footprint (128 GB Coherent Pool)</h2>
              <span class="card-subtitle">Params + Param Grads + Activation Arena + Optimizer + Aux/Scratch</span>
            </div>
            <button class="btn" id="btn-open-memory">Open Memory Viewer &rarr;</button>
          </div>
          <div id="ram-bar-box"></div>
        </section>

        <section class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Top-10 Ops by GPU Time</h2>
              <span class="card-subtitle">Click any row to open Op Profile &amp; Kernel Stats</span>
            </div>
            <button class="btn" id="btn-open-ops">All ${model.num_total_nodes || ''} Ops &rarr;</button>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Op / .tape Scope</th>
                  <th>Prec</th>
                  <th class="num">Time</th>
                  <th class="num">% GPU</th>
                  <th class="num">TFLOPS</th>
                  <th class="num">GB/s</th>
                  <th>Spills</th>
                  <th>Bound</th>
                </tr>
              </thead>
              <tbody>
                ${topOps
                  .map(
                    (op, i) => `
                  <tr class="top-op-row" style="cursor:pointer" data-nid="${op.node_id}">
                    <td class="mono">${i + 1}</td>
                    <td>
                      <div style="font-weight:600">${escHtml(op.name)}</div>
                      <div class="mono" style="font-size:11px;color:var(--mat-sys-on-surface-variant)">${escHtml(op.scope)}</div>
                    </td>
                    <td>${precisionBadgeHtml(op.precision)}</td>
                    <td class="num mono">${fmtMs(op.time_ms)}</td>
                    <td class="num">
                      <span class="pct-cell">
                        <span class="pct-track"><span class="pct-fill" style="width:${Math.min(100, op.pct_time)}%"></span></span>
                        <span class="mono">${op.pct_time.toFixed(1)}%</span>
                      </span>
                    </td>
                    <td class="num mono">${op.tflops.toFixed(1)}</td>
                    <td class="num mono">${op.gbps.toFixed(1)}</td>
                    <td>${spillBadgeHtml(op.spills)}</td>
                    <td>${boundBadgeHtml(op.boundness)}</td>
                  </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  `;

  // Wire breakdown tooltips
  container.querySelectorAll('#goodput-bar .stacked-seg').forEach((seg) => {
    seg.addEventListener('mousemove', (e) => {
      showTooltip(
        e.clientX,
        e.clientY,
        `<div class="tt-title">${escHtml(seg.dataset.label)}</div>
         <div class="tt-row"><span class="tt-k">Duration</span><span class="tt-v">${fmtMs(seg.dataset.ms)}</span></div>
         <div class="tt-row"><span class="tt-k">Share of Step</span><span class="tt-v">${Number(seg.dataset.pct).toFixed(2)}%</span></div>`
      );
    });
    seg.addEventListener('mouseleave', hideTooltip);
  });

  // Render Step-Time Stacked SVG Bar Chart
  _renderStepBarChart(container.querySelector('#step-chart-box'), stepChart, data.selected_step, onSelectStep);

  // Render Unified RAM stacked bar
  _renderRamBar(container.querySelector('#ram-bar-box'), mem);

  // Quick-jump buttons
  container.querySelector('#btn-open-trace')?.addEventListener('click', () => onSelectTool('trace'));
  container.querySelector('#btn-open-memory')?.addEventListener('click', () => onSelectTool('memory'));
  container.querySelector('#btn-open-ops')?.addEventListener('click', () => onSelectTool('op_profile'));
  container.querySelectorAll('.top-op-row').forEach((tr) => {
    tr.addEventListener('click', () => onSelectTool('op_profile'));
  });
}

function _renderStepBarChart(box, stepChart, selectedStep, onSelectStep) {
  if (!box) return;
  if (!stepChart.length) {
    box.innerHTML = `<div class="empty-state">No profiled steps available.</div>`;
    return;
  }
  const tc = getThemeColors();
  const W = Math.max(460, box.clientWidth || 640);
  const H = 210;
  const padL = 54;
  const padR = 16;
  const padT = 16;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxMs = Math.max(...stepChart.map((s) => s.wall_ms || 0), 1) * 1.15;

  const n = stepChart.length;
  const slotW = plotW / Math.max(1, n);
  const barW = Math.min(54, Math.max(18, slotW * 0.56));

  let gridLines = '';
  for (let i = 0; i <= 4; i++) {
    const val = (maxMs * i) / 4;
    const y = padT + plotH - (plotH * i) / 4;
    gridLines += `
      <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${tc.grid}" stroke-width="1"/>
      <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="${tc.axis}" font-family="var(--font-mono)">${val >= 10 ? val.toFixed(0) : val.toFixed(1)}</text>`;
  }

  let bars = '';
  stepChart.forEach((st, idx) => {
    const cx = padL + slotW * (idx + 0.5);
    const x = cx - barW / 2;
    let curY = padT + plotH;
    const isSel = selectedStep !== 'all' && Number(selectedStep) === Number(st.step_idx);

    if (isSel) {
      bars += `<rect x="${x - 4}" y="${padT}" width="${barW + 8}" height="${plotH}" rx="4" fill="${tc.primaryContainer}" opacity="0.45"/>`;
    }

    (st.breakdown || []).forEach((seg) => {
      const h = (seg.ms / maxMs) * plotH;
      if (h <= 0.3) return;
      curY -= h;
      bars += `<rect class="step-seg" data-step="${st.step_idx}" data-label="${escHtml(seg.label)}" data-ms="${seg.ms}" data-pct="${seg.pct}" data-wall="${st.wall_ms}"
                     x="${x}" y="${curY}" width="${barW}" height="${h}" fill="${seg.color}" style="cursor:pointer"/>`;
    });

    bars += `
      <text x="${cx}" y="${curY - 5}" text-anchor="middle" font-size="10.5" font-weight="600" fill="${tc.text}" font-family="var(--font-mono)">${fmtMs(st.wall_ms)}</text>
      <text x="${cx}" y="${H - 12}" text-anchor="middle" font-size="11" font-weight="${isSel ? 700 : 500}" fill="${isSel ? tc.primary : tc.axis}" font-family="var(--font-mono)">Step ${st.step_idx}</text>`;
  });

  box.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="Step time breakdown chart">
      ${gridLines}
      <text x="12" y="${padT + plotH / 2}" transform="rotate(-90 12 ${padT + plotH / 2})" text-anchor="middle" font-size="10.5" fill="${tc.axis}">Step Time (ms)</text>
      ${bars}
    </svg>`;

  box.querySelectorAll('.step-seg').forEach((rect) => {
    rect.addEventListener('mousemove', (e) => {
      showTooltip(
        e.clientX,
        e.clientY,
        `<div class="tt-title">Step ${rect.dataset.step} &middot; ${escHtml(rect.dataset.label)}</div>
         <div class="tt-row"><span class="tt-k">Segment</span><span class="tt-v">${fmtMs(rect.dataset.ms)} (${Number(rect.dataset.pct).toFixed(1)}%)</span></div>
         <div class="tt-row"><span class="tt-k">Total Step</span><span class="tt-v">${fmtMs(rect.dataset.wall)}</span></div>`
      );
    });
    rect.addEventListener('mouseleave', hideTooltip);
    rect.addEventListener('click', () => onSelectStep(String(rect.dataset.step)));
  });
}

function _renderRamBar(box, mem) {
  if (!box) return;
  const total = Math.max(1, mem.unified_ram_bytes || 128 * (1024 ** 3));
  const segs = [
    { label: 'Params', bytes: mem.param_bytes || 0, color: '#1a73e8' },
    { label: 'Param Grads', bytes: mem.param_grad_bytes || 0, color: '#9334e6' },
    { label: 'Activation Arena', bytes: mem.activation_arena_bytes || 0, color: '#e37400' },
    { label: 'Optimizer State', bytes: mem.optimizer_bytes || 0, color: '#00897b' },
    { label: 'Aux / Scratch', bytes: mem.aux_scratch_bytes || 0, color: '#f29900' },
    { label: 'Free RAM', bytes: mem.free_ram_bytes || 0, color: '#dadce0', isFree: true },
  ];

  const nvmeNote =
    (mem.nvme_offload_bytes || 0) > 0
      ? `<span class="chip chip-mode" style="margin-left:auto">NVMe Engram Offload: ${fmtBytes(mem.nvme_offload_bytes)} saved</span>`
      : '';

  box.innerHTML = `
    <div class="stacked-bar-track">
      ${segs
        .filter((s) => s.bytes > 0)
        .map((s) => {
          const pct = (100 * s.bytes) / total;
          return `<div class="stacked-seg ram-seg" style="width:${Math.max(pct, 0.4)}%;background:${s.isFree ? 'var(--mat-sys-surface-container-highest)' : s.color};color:${s.isFree ? 'var(--mat-sys-on-surface-variant)' : '#fff'}"
                       data-label="${escHtml(s.label)}" data-bytes="${s.bytes}" data-pct="${pct.toFixed(2)}">
                    ${pct >= 8 ? `${escHtml(s.label)} ${pct.toFixed(0)}%` : ''}
                  </div>`;
        })
        .join('')}
    </div>
    <div class="legend-grid" style="align-items:center">
      ${segs
        .filter((s) => s.bytes > 0 || s.label === 'Optimizer State')
        .map(
          (s) => `
        <span class="legend-item">
          <span class="legend-dot" style="background:${s.isFree ? 'var(--mat-sys-outline-variant)' : s.color}"></span>
          <span>${escHtml(s.label)}</span>
          <span class="legend-val">${fmtBytes(s.bytes)}</span>
        </span>`
        )
        .join('')}
      ${nvmeNote}
    </div>`;

  box.querySelectorAll('.ram-seg').forEach((seg) => {
    seg.addEventListener('mousemove', (e) => {
      showTooltip(
        e.clientX,
        e.clientY,
        `<div class="tt-title">${escHtml(seg.dataset.label)}</div>
         <div class="tt-row"><span class="tt-k">Size</span><span class="tt-v">${fmtBytes(seg.dataset.bytes)}</span></div>
         <div class="tt-row"><span class="tt-k">Of 128 GB Pool</span><span class="tt-v">${seg.dataset.pct}%</span></div>`
      );
    });
    seg.addEventListener('mouseleave', hideTooltip);
  });
}
