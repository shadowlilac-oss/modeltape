/* Memory Viewer: live memory over execution (XProf style) + active buffers at selected/peak step */

import {
  escHtml,
  fmtBytes,
  getThemeColors,
  hideTooltip,
  setupHiDpiCanvas,
  showTooltip,
} from './format.js';

const KIND_ORDER = ['param_grad', 'activation', 'recompute', 'act_grad', 'output'];

const KIND_COLORS = {
  param_grad: '#9334e6',
  activation: '#1a73e8',
  recompute: '#f29900',
  act_grad: '#00897b',
  output: '#d93025',
};

const KIND_LABELS = {
  param_grad: 'Param Grads',
  activation: 'Activations',
  recompute: '@recompute',
  act_grad: 'Act Grads',
  output: 'Outputs',
};

function computeStackedSeries(slots, totalSteps) {
  const n = Math.max(1, totalSteps + 1);
  const diff = {};
  KIND_ORDER.forEach((k) => {
    diff[k] = new Float64Array(n + 1);
  });
  const countDiff = new Int32Array(n + 1);

  slots.forEach((sl) => {
    const k = KIND_COLORS[sl.kind] ? sl.kind : 'activation';
    const b = Math.max(0, Math.min(totalSteps, sl.birth | 0));
    const d = Math.max(b, Math.min(totalSteps, sl.death | 0));
    diff[k][b] += sl.size_bytes;
    diff[k][d + 1] -= sl.size_bytes;
    countDiff[b] += 1;
    countDiff[d + 1] -= 1;
  });

  const series = {};
  KIND_ORDER.forEach((k) => {
    series[k] = new Float64Array(n);
  });
  const total = new Float64Array(n);
  const counts = new Int32Array(n);

  let runCnt = 0;
  const runK = {};
  KIND_ORDER.forEach((k) => { runK[k] = 0; });

  for (let i = 0; i < n; i++) {
    runCnt += countDiff[i];
    counts[i] = runCnt;
    let sum = 0;
    for (let j = 0; j < KIND_ORDER.length; j++) {
      const k = KIND_ORDER[j];
      runK[k] += diff[k][i];
      const v = Math.max(0, runK[k]);
      series[k][i] = v;
      sum += v;
    }
    total[i] = sum;
  }
  return { series, total, counts };
}

export function renderMemoryViewer(container, data) {
  const slots = data.slots || [];
  const arenaBytes = Math.max(1, Number(data.arena_bytes || 1));
  const totalSteps = Math.max(1, Number(data.phase_boundaries?.total_steps || 1));
  const fwdEnd = Number(data.phase_boundaries?.fwd_end || 0);
  const peakStep = Math.max(0, Math.min(totalSteps, Number(data.peak_step || 0)));

  const stacked = computeStackedSeries(slots, totalSteps);
  const peakLiveBytes = Math.max(Number(data.peak_live_bytes || 0), stacked.total[peakStep] || 0);

  const state = {
    selectedStep: peakStep,
    hoverStep: null,
    selectedBuf: null,
    plotRect: { padL: 64, padR: 16, padT: 22, padB: 32, plotW: 600, plotH: 250 },
  };

  function activeAt(step) {
    return slots
      .filter((sl) => sl.birth <= step && step <= sl.death)
      .sort((a, b) => b.size_bytes - a.size_bytes);
  }

  state.selectedBuf = activeAt(peakStep)[0] || slots[0] || null;

  const usedGb = (data.used_ram_bytes || 0) / (1024 ** 3);
  const totalGb = (data.unified_ram_bytes || 128 * (1024 ** 3)) / (1024 ** 3);

  container.classList.remove('full-bleed');
  container.innerHTML = `
    <div class="view-bar">
      <div>
        <span class="view-title">Memory Viewer</span>
        <span class="view-meta mono">${slots.length} buffers &middot; ${Number(data.reuse_ratio || 1).toFixed(2)}&times; arena reuse</span>
      </div>
    </div>

    <section class="metric-strip metric-strip-4">
      <div class="metric-cell">
        <div class="metric-k">Peak Live</div>
        <div class="metric-v">${fmtBytes(peakLiveBytes)}</div>
        <div class="metric-sub">at step #${peakStep} · naive ${fmtBytes(data.naive_activation_bytes)}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-k">Static Arena</div>
        <div class="metric-v">${fmtBytes(data.arena_bytes)}</div>
        <div class="metric-sub">${Number(data.reuse_ratio || 1).toFixed(2)}&times; reuse · act ${fmtBytes(data.activation_arena_bytes)}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-k">Params + Grads</div>
        <div class="metric-v">${fmtBytes((data.param_bytes || 0) + (data.param_grad_bytes || 0))}</div>
        <div class="metric-sub">${fmtBytes(data.param_bytes)} + ${fmtBytes(data.param_grad_bytes)}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-k">Unified RAM</div>
        <div class="metric-v">${usedGb.toFixed(1)} <span class="unit">/ ${totalGb.toFixed(0)} GB</span></div>
        <div class="metric-sub">${Number(data.ram_util_pct || 0).toFixed(1)}% · free ${(totalGb - usedGb).toFixed(1)} GB</div>
      </div>
    </section>

    <section class="panel" style="margin-bottom:10px">
      <div class="panel-header">
        <h2 class="panel-title">Unified Memory</h2>
        <span class="panel-meta mono">${usedGb.toFixed(2)} / ${totalGb.toFixed(0)} GB</span>
      </div>
      <div id="mem-unified-bar"></div>
    </section>

    <div class="split-with-inspector">
      <div class="col-stack">
        <section class="panel">
          <div class="toolbar-row">
            <div>
              <span class="panel-title">Memory Usage</span>
              <span class="panel-meta mono" id="mem-step-readout" style="margin-left:8px"></span>
            </div>
            <div class="toolbar-group">
              <button class="btn" id="btn-jump-peak">Peak (#${peakStep})</button>
            </div>
          </div>

          <div class="canvas-frame" style="height:290px" id="mem-canvas-wrap">
            <canvas id="mem-canvas"></canvas>
          </div>

          <div class="legend-grid">
            ${KIND_ORDER.map(
              (k) => `
              <span class="legend-item">
                <span class="legend-dot" style="background:${KIND_COLORS[k]}"></span>
                <span>${escHtml(KIND_LABELS[k])}</span>
              </span>`
            ).join('')}
            <span class="legend-item">
              <span class="legend-dot" style="background:#d93025;height:2px"></span>
              <span class="mono">Arena ${fmtBytes(arenaBytes)}</span>
            </span>
          </div>
        </section>

        <section class="panel">
          <div class="panel-header">
            <h2 class="panel-title" id="mem-table-title">Active Buffers</h2>
            <span class="panel-meta mono" id="mem-table-meta"></span>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Tensor</th>
                  <th>Kind</th>
                  <th>Shape</th>
                  <th class="num">Size</th>
                  <th class="num">% Live</th>
                  <th class="num">Lifetime</th>
                </tr>
              </thead>
              <tbody id="mem-active-tbody"></tbody>
            </table>
          </div>
        </section>
      </div>

      <aside class="panel inspector-panel" id="mem-inspector"></aside>
    </div>
  `;

  const wrap = container.querySelector('#mem-canvas-wrap');
  const canvas = container.querySelector('#mem-canvas');
  const inspector = container.querySelector('#mem-inspector');
  const tbody = container.querySelector('#mem-active-tbody');
  const tableTitle = container.querySelector('#mem-table-title');
  const tableMeta = container.querySelector('#mem-table-meta');
  const stepReadout = container.querySelector('#mem-step-readout');

  const uBar = container.querySelector('#mem-unified-bar');
  const ramTotal = Math.max(1, data.unified_ram_bytes || 128 * (1024 ** 3));
  const ramSegs = [
    { label: 'Params', bytes: data.param_bytes || 0, color: '#1a73e8' },
    { label: 'Grads', bytes: data.param_grad_bytes || 0, color: '#9334e6' },
    { label: 'Arena', bytes: data.activation_arena_bytes || 0, color: '#e37400' },
    { label: 'Optimizer', bytes: data.optimizer_bytes || 0, color: '#00897b' },
    { label: 'Aux', bytes: data.aux_scratch_bytes || 0, color: '#f29900' },
    { label: 'Free', bytes: data.free_ram_bytes || 0, isFree: true },
  ];
  uBar.innerHTML = `
    <div class="stacked-bar-track">
      ${ramSegs
        .filter((s) => s.bytes > 0)
        .map((s) => {
          const pct = (100 * s.bytes) / ramTotal;
          return `<div class="stacked-seg" style="width:${Math.max(pct, 0.5)}%;background:${s.isFree ? 'var(--mat-sys-surface-container-highest)' : s.color};color:${s.isFree ? 'var(--mat-sys-on-surface-variant)' : '#fff'}">${pct >= 9 ? `${escHtml(s.label)} ${fmtBytes(s.bytes)}` : ''}</div>`;
        })
        .join('')}
    </div>
    <div class="legend-grid">
      ${ramSegs
        .filter((s) => s.bytes > 0 || s.label === 'Optimizer')
        .map(
          (s) => `<span class="legend-item"><span class="legend-dot" style="background:${s.isFree ? 'var(--mat-sys-outline-variant)' : s.color}"></span><span>${escHtml(s.label)}</span><span class="legend-val">${fmtBytes(s.bytes)}</span></span>`
        )
        .join('')}
    </div>`;

  function renderInspector() {
    const b = state.selectedBuf;
    if (!b) {
      inspector.innerHTML = `<div class="empty-state" style="min-height:120px">No buffer selected</div>`;
      return;
    }
    inspector.innerHTML = `
      <div class="panel-header" style="margin-bottom:4px">
        <h3 class="panel-title mono" style="word-break:break-all">%${b.val_id}: ${escHtml(b.name)}</h3>
      </div>
      <div class="mono" style="font-size:11px;color:var(--mat-sys-on-surface-variant);margin-bottom:8px">${escHtml(KIND_LABELS[b.kind] || b.kind)} · ${escHtml(b.dtype)}[${(b.shape || []).join(', ')}]</div>
      <table class="kv-table">
        <tr><td>Size</td><td class="mono">${fmtBytes(b.size_bytes)}</td></tr>
        <tr><td>Arena Offset</td><td class="mono">0x${Number(b.offset).toString(16)} (${fmtBytes(b.offset)})</td></tr>
        <tr><td>Alive Steps</td><td class="mono">#${b.birth} &rarr; #${b.death} (${b.lifespan} ops)</td></tr>
        <tr><td>Aliases</td><td class="mono">${b.alias_count || 0}</td></tr>
        <tr><td>Scope</td><td class="mono" style="font-size:11px;word-break:break-all">${escHtml(b.scope)}</td></tr>
      </table>
    `;
  }

  function renderTable() {
    const st = state.selectedStep;
    const bufs = activeAt(st);
    const liveAtSt = Math.max(1, stacked.total[st] || 1);
    const phase = st < fwdEnd ? 'Forward' : 'Backward';
    const isPeak = st === peakStep;
    stepReadout.textContent = `step #${st} (${phase}) · ${fmtBytes(stacked.total[st])} live · ${bufs.length} tensors`;
    tableTitle.textContent = `Active Buffers at Step #${st}${isPeak ? ' (Peak)' : ''}`;
    tableMeta.textContent = `${Math.min(bufs.length, 40)} / ${bufs.length} · ${fmtBytes(stacked.total[st])}`;

    const shown = bufs.slice(0, 40);
    tbody.innerHTML = shown
      .map((b) => {
        const pct = (100 * b.size_bytes) / liveAtSt;
        const sel = state.selectedBuf && state.selectedBuf.val_id === b.val_id;
        return `
          <tr class="mem-row ${sel ? 'selected' : ''}" data-vid="${b.val_id}" style="cursor:pointer">
            <td class="mono">%${b.val_id} ${escHtml(b.name)}</td>
            <td><span class="legend-item"><span class="legend-dot" style="background:${KIND_COLORS[b.kind] || '#1a73e8'}"></span>${escHtml(KIND_LABELS[b.kind] || b.kind)}</span></td>
            <td class="mono">${escHtml(b.dtype)}[${(b.shape || []).join(', ')}]</td>
            <td class="num mono">${fmtBytes(b.size_bytes)}</td>
            <td class="num">
              <span class="pct-cell">
                <span class="pct-track"><span class="pct-fill" style="width:${Math.min(100, pct)}%;background:${KIND_COLORS[b.kind] || '#1a73e8'}"></span></span>
                <span class="mono">${pct.toFixed(1)}%</span>
              </span>
            </td>
            <td class="num mono">#${b.birth} &rarr; #${b.death}</td>
          </tr>`;
      })
      .join('');

    const byVid = new Map(shown.map((b) => [b.val_id, b]));
    tbody.querySelectorAll('.mem-row').forEach((tr) => {
      tr.addEventListener('click', () => {
        state.selectedBuf = byVid.get(Number(tr.dataset.vid)) || state.selectedBuf;
        renderInspector();
        renderTable();
        drawPlot();
      });
    });
  }

  function drawPlot() {
    const tc = getThemeColors();
    const W = Math.max(480, wrap.clientWidth || 720);
    const H = 286;
    const ctx = setupHiDpiCanvas(canvas, W, H);
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, W, H);

    const padL = 64;
    const padR = 16;
    const padT = 22;
    const padB = 32;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    state.plotRect = { padL, padR, padT, padB, plotW, plotH };

    const maxY = Math.max(arenaBytes, peakLiveBytes, 1) * 1.1;
    const xOf = (step) => padL + (step / Math.max(1, totalSteps)) * plotW;
    const yOf = (bytes) => padT + plotH - (bytes / maxY) * plotH;

    // Forward / Backward phase background
    if (fwdEnd > 0 && fwdEnd < totalSteps) {
      const fx = xOf(fwdEnd);
      ctx.fillStyle = tc.bandBwd;
      ctx.fillRect(fx, padT, padL + plotW - fx, plotH);
      ctx.strokeStyle = tc.outline;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(fx, padT);
      ctx.lineTo(fx, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = tc.textMuted;
      ctx.font = '500 10.5px var(--font-plain)';
      ctx.fillText('Forward', padL + 6, padT + 13);
      ctx.fillText('Backward', fx + 6, padT + 13);
    }

    // Horizontal Y grid
    ctx.font = '400 10px var(--font-mono)';
    for (let i = 0; i <= 4; i++) {
      const val = (maxY * i) / 4;
      const y = yOf(val);
      ctx.strokeStyle = tc.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillStyle = tc.axis;
      ctx.textAlign = 'right';
      ctx.fillText(fmtBytes(val), padL - 7, y + 3.5);
    }

    // Highlight selected buffer's lifespan band [birth, death]
    if (state.selectedBuf) {
      const bx1 = xOf(state.selectedBuf.birth);
      const bx2 = xOf(state.selectedBuf.death);
      ctx.fillStyle = tc.dark ? 'rgba(168,199,250,0.10)' : 'rgba(11,87,208,0.08)';
      ctx.fillRect(bx1, padT, Math.max(2, bx2 - bx1), plotH);
    }

    // Stacked area bands (sample up to ~360 points for crisp, fast rendering)
    const stepStride = Math.max(1, Math.floor(totalSteps / 360));
    const xs = [];
    for (let s = 0; s <= totalSteps; s += stepStride) xs.push(s);
    if (xs[xs.length - 1] !== totalSteps) xs.push(totalSteps);

    const cumPrev = new Float64Array(xs.length);
    const cumNext = new Float64Array(xs.length);

    KIND_ORDER.forEach((k) => {
      let hasAny = false;
      for (let i = 0; i < xs.length; i++) {
        const v = stacked.series[k][xs[i]];
        cumNext[i] = cumPrev[i] + v;
        if (v > 0) hasAny = true;
      }
      if (!hasAny) return;

      ctx.fillStyle = KIND_COLORS[k];
      ctx.globalAlpha = 0.55;
      ctx.beginPath();
      for (let i = 0; i < xs.length; i++) {
        const x = xOf(xs[i]);
        const y = yOf(cumNext[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      for (let i = xs.length - 1; i >= 0; i--) {
        ctx.lineTo(xOf(xs[i]), yOf(cumPrev[i]));
      }
      ctx.closePath();
      ctx.fill();
      ctx.globalAlpha = 1;

      cumPrev.set(cumNext);
    });

    // Crisp top outline of total live memory
    ctx.strokeStyle = tc.text;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i < xs.length; i++) {
      const x = xOf(xs[i]);
      const y = yOf(stacked.total[xs[i]]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Static arena ceiling line
    const arenaY = yOf(arenaBytes);
    ctx.strokeStyle = '#d93025';
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, arenaY);
    ctx.lineTo(padL + plotW, arenaY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#d93025';
    ctx.font = '500 10px var(--font-mono)';
    ctx.textAlign = 'right';
    ctx.fillText(`Arena ${fmtBytes(arenaBytes)}`, padL + plotW - 4, arenaY - 5);

    // Selected step vertical marker
    const selX = xOf(state.selectedStep);
    const selY = yOf(stacked.total[state.selectedStep]);
    ctx.strokeStyle = tc.primary;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(selX, padT);
    ctx.lineTo(selX, padT + plotH);
    ctx.stroke();
    ctx.fillStyle = tc.primary;
    ctx.beginPath();
    ctx.arc(selX, selY, 3.5, 0, Math.PI * 2);
    ctx.fill();

    // Hover crosshair
    if (state.hoverStep !== null && state.hoverStep !== state.selectedStep) {
      const hx = xOf(state.hoverStep);
      ctx.strokeStyle = tc.axis;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(hx, padT);
      ctx.lineTo(hx, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // X ticks
    ctx.textAlign = 'center';
    ctx.font = '400 10px var(--font-mono)';
    const xTicks = 6;
    for (let i = 0; i <= xTicks; i++) {
      const st = Math.round((totalSteps * i) / xTicks);
      ctx.fillStyle = tc.axis;
      ctx.fillText(`#${st}`, xOf(st), padT + plotH + 14);
    }
    ctx.fillStyle = tc.textMuted;
    ctx.font = '500 10.5px var(--font-plain)';
    ctx.fillText('Execution Step (SSA op index)', padL + plotW / 2, H - 5);
    ctx.textAlign = 'left';

    ctx.strokeStyle = tc.outline;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);
  }

  function stepFromMouse(clientX) {
    const rect = canvas.getBoundingClientRect();
    const mx = clientX - rect.left;
    const { padL, plotW } = state.plotRect;
    const ratio = Math.max(0, Math.min(1, (mx - padL) / Math.max(1, plotW)));
    return Math.round(ratio * totalSteps);
  }

  canvas.addEventListener('mousemove', (e) => {
    const st = stepFromMouse(e.clientX);
    state.hoverStep = st;
    const phase = st < fwdEnd ? 'Forward' : 'Backward';
    const rows = KIND_ORDER
      .filter((k) => stacked.series[k][st] > 0)
      .map((k) => `<div class="tt-row"><span class="tt-k">${escHtml(KIND_LABELS[k])}</span><span class="tt-v">${fmtBytes(stacked.series[k][st])}</span></div>`)
      .join('');
    showTooltip(
      e.clientX,
      e.clientY,
      `<div class="tt-title">Step #${st} (${phase})</div>
       <div class="tt-row"><span class="tt-k">Total Live</span><span class="tt-v">${fmtBytes(stacked.total[st])}</span></div>
       <div class="tt-row"><span class="tt-k">Tensors</span><span class="tt-v">${stacked.counts[st]}</span></div>
       ${rows}`
    );
    drawPlot();
  });

  canvas.addEventListener('mouseleave', () => {
    state.hoverStep = null;
    hideTooltip();
    drawPlot();
  });

  canvas.addEventListener('click', (e) => {
    state.selectedStep = stepFromMouse(e.clientX);
    const bufs = activeAt(state.selectedStep);
    if (bufs.length && (!state.selectedBuf || !bufs.some((b) => b.val_id === state.selectedBuf.val_id))) {
      state.selectedBuf = bufs[0];
    }
    renderInspector();
    renderTable();
    drawPlot();
  });

  container.querySelector('#btn-jump-peak').addEventListener('click', () => {
    state.selectedStep = peakStep;
    state.selectedBuf = activeAt(peakStep)[0] || state.selectedBuf;
    renderInspector();
    renderTable();
    drawPlot();
  });

  renderInspector();
  renderTable();
  drawPlot();
}
