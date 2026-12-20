/* Overview: single-column full-width sections (metrics, breakdown, step time, RAM, categories, top ops, environment) */

import {
  boundBadgeHtml,
  CATEGORY_COLORS,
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
  const breakdown = data.breakdown || [];
  const stepChart = data.step_chart || [];
  const topOps = data.top_ops || [];
  const opCats = data.op_categories || [];

  const usedGb = (mem.used_ram_bytes || 0) / (1024 ** 3);
  const totalGb = (mem.unified_ram_bytes || 128 * (1024 ** 3)) / (1024 ** 3);
  const hfuDelta = Math.max(0, (kpis.hfu_pct || 0) - (kpis.mfu_pct || 0));
  const peakBw = Number(hw.peak_bw_gbps || 273);
  const isHwBw = kpis.bw_source && kpis.bw_source !== 'analytical_logical';
  const bwLabel = isHwBw ? 'DRAM BW' : 'Logical BW';
  const bwSub = isHwBw
    ? `${Number(kpis.bw_util_pct || 0).toFixed(1)}% of ${peakBw} GB/s (CUPTI)`
    : `analytical tensor traffic (peak ${peakBw} GB/s)`;
  const precSummary = kpis.precision_summary || [];
  const mfuSub = `${Number(kpis.achieved_model_tflops || 0).toFixed(1)} / ${Number(kpis.peak_tflops || 125).toFixed(0)} TF mixed` +
    (precSummary.length ? ` · ${precSummary.map((p) => `${p.short_label} ${Number(p.active_mfu_pct || 0).toFixed(0)}%`).join(' / ')}` : '');
  const envPrecStr = precSummary.length
    ? `${Number(kpis.peak_tflops || 125).toFixed(0)} TF mixed (` +
      precSummary.map((p) => `${p.short_label} ${Number(p.pct_flops ?? p.pct_step_time ?? 0).toFixed(0)}% @ ${Number(p.peak_tflops).toFixed(0)}`).join(', ') +
      ')'
    : escHtml(precLabel(kpis.active_precision));
  const stepLabel =
    data.selected_step === 'all'
      ? `avg (${stepChart.length} step${stepChart.length === 1 ? '' : 's'})`
      : `step ${data.selected_step}`;

  container.classList.remove('full-bleed');
  container.innerHTML = `
    <div class="section-stack">
      <div class="view-bar" style="margin-bottom:0">
        <div>
          <span class="view-title">Overview</span>
          <span class="view-meta mono">${escHtml(model.name || '')} &middot; ${escHtml(hw.short_name || 'GB10')} &middot; ${escHtml(stepLabel)}</span>
        </div>
      </div>

      <section class="metric-strip" style="margin-bottom:0" aria-label="Summary metrics">
        <div class="metric-cell">
          <div class="metric-k">MFU${precSummary.length > 1 ? ' (time-wt avg)' : ''}${hfuDelta > 0.1 ? ` · HFU ${Number(kpis.hfu_pct || 0).toFixed(1)}%` : ''}</div>
          <div class="metric-v">${Number(kpis.mfu_pct || 0).toFixed(1)}<span class="unit">%</span></div>
          <div class="metric-sub">${escHtml(mfuSub)}</div>
        </div>
        <div class="metric-cell">
          <div class="metric-k">Goodput</div>
          <div class="metric-v">${Number(kpis.goodput_pct || 0).toFixed(1)}<span class="unit">%</span></div>
          <div class="metric-sub">non-compute ${Math.max(0, 100 - (kpis.goodput_pct || 0)).toFixed(1)}%</div>
        </div>
        <div class="metric-cell">
          <div class="metric-k">${bwLabel}</div>
          <div class="metric-v">${Number(kpis.achieved_bw_gbps || 0).toFixed(1)} <span class="unit">GB/s</span></div>
          <div class="metric-sub">${escHtml(bwSub)}</div>
        </div>
        <div class="metric-cell">
          <div class="metric-k">Throughput</div>
          <div class="metric-v">${fmtNum(kpis.throughput_tok_s || 0)} <span class="unit">tok/s</span></div>
          <div class="metric-sub">${fmtMs(kpis.step_time_ms || 0)}/step · T=${fmtNum(model.seq_len || 0)}</div>
        </div>
        <div class="metric-cell">
          <div class="metric-k">Packing</div>
          <div class="metric-v">${Number(kpis.packing_util_pct || 100).toFixed(1)}<span class="unit">%</span></div>
          <div class="metric-sub">${fmtNum(inp.tokens_real || model.seq_len || 0)} / ${fmtNum(inp.tokens_total || model.seq_len || 0)} tok</div>
        </div>
        <div class="metric-cell">
          <div class="metric-k">Unified RAM</div>
          <div class="metric-v">${usedGb.toFixed(1)} <span class="unit">/ ${totalGb.toFixed(0)} GB</span></div>
          <div class="metric-sub">arena ${fmtBytes(mem.arena_bytes || 0)} · ${Number(mem.reuse_ratio || 1).toFixed(2)}&times;</div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Step-Time Breakdown</h2>
          <span class="panel-meta mono">${fmtMs(kpis.step_time_ms || 0)}</span>
        </div>
        <div class="stacked-bar-track" id="goodput-bar">
          ${breakdown
            .filter((s) => s.pct > 0.01)
            .map(
              (s) => `
            <div class="stacked-seg" data-seg="${escHtml(s.key)}"
                 style="width:${s.pct}%;background:${s.color}"
                 data-label="${escHtml(s.label)}" data-ms="${s.ms}" data-pct="${s.pct}">
              ${s.pct >= 8 ? `${escHtml(s.label)} ${s.pct.toFixed(1)}%` : s.pct >= 4 ? `${s.pct.toFixed(0)}%` : ''}
            </div>`
            )
            .join('')}
        </div>
        <div class="legend-grid">
          ${breakdown
            .filter((s) => s.ms > 0 || s.key === 'useful_compute')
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

      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Step Time</h2>
          <button class="link-btn" id="btn-open-trace">Trace Viewer</button>
        </div>
        <div id="step-chart-box" style="width:100%;height:218px;"></div>
      </section>

      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Unified Memory</h2>
          <button class="link-btn" id="btn-open-memory">Memory Viewer</button>
        </div>
        <div id="ram-bar-box"></div>
      </section>

      <div class="two-col-row">
        <section class="panel">
          <div class="panel-header">
            <h2 class="panel-title">GPU Time by Category</h2>
            <button class="link-btn" id="btn-open-ops-cat">Op Profile</button>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Category</th>
                  <th class="num">Ops</th>
                  <th class="num">Time</th>
                  <th class="num">% GPU</th>
                </tr>
              </thead>
              <tbody>
                ${opCats
                  .map(
                    (c) => `
                  <tr>
                    <td>
                      <span class="legend-item">
                        <span class="legend-dot" style="background:${CATEGORY_COLORS[c.category] || '#5f6368'}"></span>
                        <span>${escHtml(c.category)}</span>
                      </span>
                    </td>
                    <td class="num mono">${c.op_count}</td>
                    <td class="num mono">${fmtMs(c.time_ms)}</td>
                    <td class="num">
                      <span class="pct-cell">
                        <span class="pct-track"><span class="pct-fill" style="width:${Math.min(100, c.pct)}%;background:${CATEGORY_COLORS[c.category] || '#1a73e8'}"></span></span>
                        <span class="mono">${c.pct.toFixed(1)}%</span>
                      </span>
                    </td>
                  </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>
        </section>

        <section class="panel">
          <div class="panel-header">
            <h2 class="panel-title">Environment</h2>
          </div>
          <table class="kv-table">
            <tr><td>Device</td><td class="mono">${escHtml(hw.short_name || 'GB10 SM121A')} (${hw.num_sms || 48} SM)</td></tr>
            <tr><td>Memory</td><td class="mono">273 GB/s · ${totalGb.toFixed(0)} GB</td></tr>
            <tr><td>Precisions</td><td class="mono">${escHtml(envPrecStr)}</td></tr>
            <tr><td>Parameters</td><td class="mono">${fmtNum(model.total_param_elements || 0)} (${model.num_params || 0})</td></tr>
            <tr><td>SSA Nodes</td><td class="mono">${model.num_fwd_nodes || 0} fwd / ${model.num_recompute_nodes || 0} rc / ${(model.num_bwd_nodes || 0) - (model.num_recompute_nodes || 0)} bwd</td></tr>
            <tr><td>CUDA Graph</td><td class="mono">${model.cudagraph ? 'on' : 'off'}</td></tr>
            <tr><td>Max Spill</td><td>${spillBadgeHtml(model.max_spill_bytes || 0)}</td></tr>
            <tr><td>Compile</td><td class="mono">${Number(model.frontend_compile_ms || 0).toFixed(1)} ms</td></tr>
          </table>
        </section>
      </div>

      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Top Ops</h2>
          <button class="link-btn" id="btn-open-ops">All ${model.num_total_nodes || ''} ops</button>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Op</th>
                <th>Scope</th>
                <th>Prec</th>
                <th class="num">Time</th>
                <th class="num">% GPU</th>
                <th class="num">TFLOPS</th>
                <th class="num">GB/s</th>
                <th>Spill</th>
                <th>Bound</th>
              </tr>
            </thead>
            <tbody>
              ${topOps
                .map(
                  (op, i) => `
                <tr class="top-op-row" style="cursor:pointer" data-nid="${op.node_id}">
                  <td class="mono">${i + 1}</td>
                  <td>${escHtml(op.name)}</td>
                  <td class="mono" style="font-size:11.5px;color:var(--mat-sys-on-surface-variant)">${escHtml(op.scope)}</td>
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
  `;

  container.querySelectorAll('#goodput-bar .stacked-seg').forEach((seg) => {
    seg.addEventListener('mousemove', (e) => {
      showTooltip(
        e.clientX,
        e.clientY,
        `<div class="tt-title">${escHtml(seg.dataset.label)}</div>
         <div class="tt-row"><span class="tt-k">Time</span><span class="tt-v">${fmtMs(seg.dataset.ms)}</span></div>
         <div class="tt-row"><span class="tt-k">Share</span><span class="tt-v">${Number(seg.dataset.pct).toFixed(2)}%</span></div>`
      );
    });
    seg.addEventListener('mouseleave', hideTooltip);
  });

  _renderStepBarChart(container.querySelector('#step-chart-box'), stepChart, data.selected_step, onSelectStep);
  _renderRamBar(container.querySelector('#ram-bar-box'), mem);

  container.querySelector('#btn-open-trace')?.addEventListener('click', () => onSelectTool('trace'));
  container.querySelector('#btn-open-memory')?.addEventListener('click', () => onSelectTool('memory'));
  container.querySelector('#btn-open-ops')?.addEventListener('click', () => onSelectTool('op_profile'));
  container.querySelector('#btn-open-ops-cat')?.addEventListener('click', () => onSelectTool('op_profile'));
  container.querySelectorAll('.top-op-row').forEach((tr) => {
    tr.addEventListener('click', () => onSelectTool('op_profile'));
  });
}

function _renderStepBarChart(box, stepChart, selectedStep, onSelectStep) {
  if (!box) return;
  if (!stepChart.length) {
    box.innerHTML = `<div class="empty-state" style="min-height:140px">No steps</div>`;
    return;
  }
  const tc = getThemeColors();
  const W = Math.max(480, box.clientWidth || 900);
  const H = 214;
  const padL = 52;
  const padR = 16;
  const padT = 18;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxMs = Math.max(...stepChart.map((s) => s.wall_ms || 0), 1) * 1.15;

  const n = stepChart.length;
  const slotW = plotW / Math.max(1, n);
  const barW = Math.min(56, Math.max(18, slotW * 0.48));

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
      bars += `<rect x="${x - 4}" y="${padT}" width="${barW + 8}" height="${plotH}" rx="2" fill="${tc.primaryContainer}" opacity="0.45"/>`;
    }

    (st.breakdown || []).forEach((seg) => {
      const h = (seg.ms / maxMs) * plotH;
      if (h <= 0.3) return;
      curY -= h;
      bars += `<rect class="step-seg" data-step="${st.step_idx}" data-label="${escHtml(seg.label)}" data-ms="${seg.ms}" data-pct="${seg.pct}" data-wall="${st.wall_ms}"
                     x="${x}" y="${curY}" width="${barW}" height="${h}" fill="${seg.color}" style="cursor:pointer"/>`;
    });

    bars += `
      <text x="${cx}" y="${curY - 5}" text-anchor="middle" font-size="10.5" font-weight="500" fill="${tc.text}" font-family="var(--font-mono)">${fmtMs(st.wall_ms)}</text>
      <text x="${cx}" y="${H - 10}" text-anchor="middle" font-size="11" font-weight="${isSel ? 600 : 400}" fill="${isSel ? tc.primary : tc.axis}" font-family="var(--font-mono)">#${st.step_idx}</text>`;
  });

  box.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="Step time">
      ${gridLines}
      <text x="12" y="${padT + plotH / 2}" transform="rotate(-90 12 ${padT + plotH / 2})" text-anchor="middle" font-size="10.5" fill="${tc.axis}">ms</text>
      ${bars}
    </svg>`;

  box.querySelectorAll('.step-seg').forEach((rect) => {
    rect.addEventListener('mousemove', (e) => {
      showTooltip(
        e.clientX,
        e.clientY,
        `<div class="tt-title">Step ${rect.dataset.step} &middot; ${escHtml(rect.dataset.label)}</div>
         <div class="tt-row"><span class="tt-k">Segment</span><span class="tt-v">${fmtMs(rect.dataset.ms)} (${Number(rect.dataset.pct).toFixed(1)}%)</span></div>
         <div class="tt-row"><span class="tt-k">Step</span><span class="tt-v">${fmtMs(rect.dataset.wall)}</span></div>`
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
    { label: 'Grads', bytes: mem.param_grad_bytes || 0, color: '#9334e6' },
    { label: 'Arena', bytes: mem.activation_arena_bytes || 0, color: '#e37400' },
    { label: 'Optimizer', bytes: mem.optimizer_bytes || 0, color: '#00897b' },
    { label: 'Aux', bytes: mem.aux_scratch_bytes || 0, color: '#f29900' },
    { label: 'Free', bytes: mem.free_ram_bytes || 0, isFree: true },
  ];

  box.innerHTML = `
    <div class="stacked-bar-track">
      ${segs
        .filter((s) => s.bytes > 0)
        .map((s) => {
          const pct = (100 * s.bytes) / total;
          return `<div class="stacked-seg ram-seg" style="width:${Math.max(pct, 0.4)}%;background:${s.isFree ? 'var(--mat-sys-surface-container-highest)' : s.color};color:${s.isFree ? 'var(--mat-sys-on-surface-variant)' : '#fff'}"
                       data-label="${escHtml(s.label)}" data-bytes="${s.bytes}" data-pct="${pct.toFixed(2)}">
                    ${pct >= 9 ? `${escHtml(s.label)} ${pct.toFixed(0)}%` : ''}
                  </div>`;
        })
        .join('')}
    </div>
    <div class="legend-grid">
      ${segs
        .filter((s) => s.bytes > 0 || s.label === 'Optimizer')
        .map(
          (s) => `
        <span class="legend-item">
          <span class="legend-dot" style="background:${s.isFree ? 'var(--mat-sys-outline-variant)' : s.color}"></span>
          <span>${escHtml(s.label)}</span>
          <span class="legend-val">${fmtBytes(s.bytes)}</span>
        </span>`
        )
        .join('')}
      ${(mem.nvme_offload_bytes || 0) > 0 ? `<span class="legend-item"><span class="legend-val">NVMe offload ${fmtBytes(mem.nvme_offload_bytes)}</span></span>` : ''}
    </div>`;

  box.querySelectorAll('.ram-seg').forEach((seg) => {
    seg.addEventListener('mousemove', (e) => {
      showTooltip(
        e.clientX,
        e.clientY,
        `<div class="tt-title">${escHtml(seg.dataset.label)}</div>
         <div class="tt-row"><span class="tt-k">Size</span><span class="tt-v">${fmtBytes(seg.dataset.bytes)}</span></div>
         <div class="tt-row"><span class="tt-k">Share</span><span class="tt-v">${seg.dataset.pct}%</span></div>`
      );
    });
    seg.addEventListener('mouseleave', hideTooltip);
  });
}
