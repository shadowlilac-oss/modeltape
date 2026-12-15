/* Tab 5: Memory Viewer — 2D Static Arena Lifetime Plot (MemoryPlan) + Unified RAM Composition */

import {
  escHtml,
  fmtBytes,
  getThemeColors,
  hideTooltip,
  setupHiDpiCanvas,
  showTooltip,
} from './format.js';

const KIND_COLORS = {
  activation: '#1a73e8',
  recompute: '#f29900',
  act_grad: '#00897b',
  param_grad: '#9334e6',
  output: '#d93025',
};

const KIND_LABELS = {
  activation: 'Forward Activation',
  recompute: '@recompute Activation',
  act_grad: 'Activation Grad',
  param_grad: 'Param Grad (Persistent Tail)',
  output: 'Model Output',
};

export function renderMemoryViewer(container, data) {
  const slots = data.slots || [];
  const arenaBytes = Math.max(1, Number(data.arena_bytes || 1));
  const totalSteps = Math.max(1, Number(data.phase_boundaries?.total_steps || 1));
  const fwdEnd = Number(data.phase_boundaries?.fwd_end || 0);
  const recompRanges = data.phase_boundaries?.recompute_ranges || [];
  const liveCurve = data.live_curve || [];
  const topBuffers = data.top_buffers || [];

  const state = {
    kindFilter: 'all',
    showLiveCurve: true,
    selected: topBuffers[0] || slots[0] || null,
    hitRects: [],
  };

  const usedGb = (data.used_ram_bytes || 0) / (1024 ** 3);
  const totalGb = (data.unified_ram_bytes || 128 * (1024 ** 3)) / (1024 ** 3);

  container.classList.remove('full-bleed');
  container.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">Memory Viewer — Static Arena &amp; Buffer Lifetimes</h1>
        <p class="page-subtitle">
          Exact 256B-aligned static MemoryPlan offsets across SSA execution (fwd &rarr; @recompute &rarr; bwd) &middot; 128 GB GB10 Unified RAM
        </p>
      </div>
      <div class="toolbar-group">
        <span class="chip chip-hw mono">${Number(data.reuse_ratio || 1).toFixed(2)}&times; Static Reuse</span>
        <span class="chip chip-mode mono">${slots.length} Live Arena Buffers</span>
      </div>
    </div>

    <section class="kpi-grid kpi-grid-4">
      <div class="kpi-card" style="--kpi-accent:#e37400">
        <div class="kpi-label"><span>Peak Static Arena</span><span>Contiguous</span></div>
        <div class="kpi-value">${fmtBytes(data.arena_bytes)}</div>
        <div class="kpi-sub">vs <span class="mono">${fmtBytes(data.naive_activation_bytes)}</span> naive<br>Peak live @ SSA step <strong class="mono">#${data.peak_step}</strong></div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, (data.arena_bytes / Math.max(1, data.naive_activation_bytes)) * 100)}%"></div></div>
      </div>

      <div class="kpi-card" style="--kpi-accent:#188038">
        <div class="kpi-label"><span>Arena Reuse Ratio</span><span>Best-Fit Pack</span></div>
        <div class="kpi-value">${Number(data.reuse_ratio || 1).toFixed(2)}&times;</div>
        <div class="kpi-sub">Zero dynamic cudaMalloc<br>Activation arena: <span class="mono">${fmtBytes(data.activation_arena_bytes)}</span></div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, (data.reuse_ratio || 1) * 12)}%"></div></div>
      </div>

      <div class="kpi-card" style="--kpi-accent:#1a73e8">
        <div class="kpi-label"><span>Params + Grads</span><span>Persistent</span></div>
        <div class="kpi-value">${fmtBytes((data.param_bytes || 0) + (data.param_grad_bytes || 0))}</div>
        <div class="kpi-sub">
          Params: <span class="mono">${fmtBytes(data.param_bytes)}</span> &middot;
          Grads: <span class="mono">${fmtBytes(data.param_grad_bytes)}</span><br>
          ${Object.entries(data.params_by_dtype || {}).map(([dt, nb]) => `${dt.toUpperCase()}: ${fmtBytes(nb)}`).join(' · ') || 'BF16'}
        </div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, (100 * (data.param_bytes || 0)) / Math.max(1, data.unified_ram_bytes))}%"></div></div>
      </div>

      <div class="kpi-card" style="--kpi-accent:#00639b">
        <div class="kpi-label"><span>Unified RAM Used</span><span class="mono">${Number(data.ram_util_pct || 0).toFixed(1)}%</span></div>
        <div class="kpi-value">${usedGb.toFixed(2)} <span style="font-size:14px;font-weight:500">/ ${totalGb.toFixed(0)} GB</span></div>
        <div class="kpi-sub">
          Optimizer: <span class="mono">${fmtBytes(data.optimizer_bytes)}</span> &middot;
          Free: <strong class="mono">${(totalGb - usedGb).toFixed(1)} GB</strong><br>
          ${data.nvme_offload_bytes > 0 ? `NVMe Engram offloaded: <strong class="mono">${fmtBytes(data.nvme_offload_bytes)}</strong>` : 'Coherent CPU+GPU LPDDR5X'}
        </div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, data.ram_util_pct || 0)}%"></div></div>
      </div>
    </section>

    <!-- UNIFIED RAM STACKED BAR -->
    <section class="card" style="margin-bottom:14px">
      <div class="card-header">
        <h2 class="card-title">GB10 128 GB Unified Memory Breakdown</h2>
        <span class="card-subtitle">Param Grads reside cleanly inside the Static Arena tail (zero double-counting)</span>
      </div>
      <div id="mem-unified-bar"></div>
    </section>

    <!-- 2D STATIC ARENA LIFETIME PLOT + BUFFER INSPECTOR -->
    <div class="split-with-inspector">
      <div class="col-stack">
        <section class="card">
          <div class="toolbar-row" style="margin-bottom:10px">
            <div>
              <h2 class="card-title">2D Static Arena Lifetime Map ([birth, death] &times; [offset, offset + size])</h2>
              <span class="card-subtitle">Hover any buffer rectangle for byte offsets &amp; lifespan &middot; click to pin in inspector</span>
            </div>
            <div class="toolbar-group">
              <div class="pill-group" id="mem-kind-pills">
                <button class="pill-btn active" data-kind="all">All</button>
                <button class="pill-btn" data-kind="activation">Fwd Act</button>
                <button class="pill-btn" data-kind="recompute">@recompute</button>
                <button class="pill-btn" data-kind="act_grad">Act Grad</button>
                <button class="pill-btn" data-kind="param_grad">Param Grad</button>
              </div>
              <button class="btn active" id="btn-live-curve">Live Curve</button>
            </div>
          </div>

          <div class="canvas-frame" style="height:352px" id="mem-canvas-wrap">
            <canvas id="mem-canvas"></canvas>
          </div>

          <div class="legend-grid">
            ${Object.entries(KIND_LABELS)
              .map(
                ([k, lbl]) => `
              <span class="legend-item">
                <span class="legend-dot" style="background:${KIND_COLORS[k]}"></span>
                <span>${escHtml(lbl)}</span>
              </span>`
              )
              .join('')}
            <span class="legend-item">
              <span class="legend-dot" style="background:#d93025;height:2px"></span>
              <span>Peak Arena Line (${fmtBytes(data.arena_bytes)})</span>
            </span>
          </div>
        </section>

        <section class="card">
          <div class="card-header">
            <h2 class="card-title">Largest Static Arena Buffers (Top ${topBuffers.length})</h2>
            <span class="card-subtitle">Click row to highlight buffer in 2D lifetime plot</span>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Buffer</th>
                  <th>Kind</th>
                  <th>Shape / Dtype</th>
                  <th class="num">Offset</th>
                  <th class="num">Aligned Size</th>
                  <th class="num">Lifetime (SSA)</th>
                  <th class="num">Aliases</th>
                </tr>
              </thead>
              <tbody id="mem-top-tbody"></tbody>
            </table>
          </div>
        </section>
      </div>

      <aside class="card inspector-card" id="mem-inspector"></aside>
    </div>
  `;

  const wrap = container.querySelector('#mem-canvas-wrap');
  const canvas = container.querySelector('#mem-canvas');
  const inspector = container.querySelector('#mem-inspector');
  const tbody = container.querySelector('#mem-top-tbody');

  // Render Unified RAM stacked bar
  const uBar = container.querySelector('#mem-unified-bar');
  const ramTotal = Math.max(1, data.unified_ram_bytes || 128 * (1024 ** 3));
  const ramSegs = [
    { label: 'Params', bytes: data.param_bytes || 0, color: '#1a73e8' },
    { label: 'Param Grads', bytes: data.param_grad_bytes || 0, color: '#9334e6' },
    { label: 'Activation Arena', bytes: data.activation_arena_bytes || 0, color: '#e37400' },
    { label: 'Optimizer State', bytes: data.optimizer_bytes || 0, color: '#00897b' },
    { label: 'Aux / Scratch', bytes: data.aux_scratch_bytes || 0, color: '#f29900' },
    { label: 'Free Unified RAM', bytes: data.free_ram_bytes || 0, isFree: true },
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
        .filter((s) => s.bytes > 0 || s.label === 'Optimizer State')
        .map(
          (s) => `<span class="legend-item"><span class="legend-dot" style="background:${s.isFree ? 'var(--mat-sys-outline-variant)' : s.color}"></span><span>${escHtml(s.label)}</span><span class="legend-val">${fmtBytes(s.bytes)}</span></span>`
        )
        .join('')}
    </div>`;

  function renderInspector() {
    const b = state.selected;
    if (!b) {
      inspector.innerHTML = `<div class="empty-state" style="min-height:160px">Click a buffer block to inspect</div>`;
      return;
    }
    inspector.innerHTML = `
      <div class="card-header" style="margin-bottom:6px">
        <h3 class="card-title mono" style="word-break:break-all">%${b.val_id}: ${escHtml(b.name)}</h3>
      </div>
      <div class="toolbar-group" style="margin-bottom:10px">
        <span class="chip chip-hw" style="background:${KIND_COLORS[b.kind] || '#1a73e8'};color:#fff">${escHtml(KIND_LABELS[b.kind] || b.kind)}</span>
        <span class="chip chip-mode mono">${escHtml(b.dtype)}[${(b.shape || []).join(', ')}]</span>
      </div>
      <table class="kv-table">
        <tr><td>Arena Offset</td><td class="mono">0x${Number(b.offset).toString(16)} (${fmtBytes(b.offset)})</td></tr>
        <tr><td>End Offset</td><td class="mono">${fmtBytes(b.offset + b.size_bytes)}</td></tr>
        <tr><td>Aligned Size</td><td class="mono">${fmtBytes(b.size_bytes)}</td></tr>
        <tr><td>Birth SSA Step</td><td class="mono">#${b.birth}</td></tr>
        <tr><td>Death SSA Step</td><td class="mono">#${b.death}</td></tr>
        <tr><td>Lifespan</td><td class="mono">${b.lifespan} nodes</td></tr>
        <tr><td>Zero-Copy Aliases</td><td class="mono">${b.alias_count || 0}</td></tr>
        <tr><td>Producer Scope</td><td class="mono" style="font-size:11px;word-break:break-all">${escHtml(b.scope)}</td></tr>
      </table>
    `;
  }

  function renderTable() {
    tbody.innerHTML = topBuffers
      .map(
        (b) => `
      <tr class="mem-row ${state.selected && state.selected.val_id === b.val_id ? 'selected' : ''}" data-vid="${b.val_id}" style="cursor:pointer">
        <td class="mono" style="font-weight:600">%${b.val_id} ${escHtml(b.name)}</td>
        <td><span class="legend-item"><span class="legend-dot" style="background:${KIND_COLORS[b.kind] || '#1a73e8'}"></span>${escHtml(b.kind)}</span></td>
        <td class="mono">${escHtml(b.dtype)}[${(b.shape || []).join(', ')}]</td>
        <td class="num mono">${fmtBytes(b.offset)}</td>
        <td class="num mono">${fmtBytes(b.size_bytes)}</td>
        <td class="num mono">${b.birth} &rarr; ${b.death}</td>
        <td class="num mono">${b.alias_count || 0}</td>
      </tr>`
      )
      .join('');

    const byVid = new Map(topBuffers.map((b) => [b.val_id, b]));
    tbody.querySelectorAll('.mem-row').forEach((tr) => {
      tr.addEventListener('click', () => {
        state.selected = byVid.get(Number(tr.dataset.vid)) || state.selected;
        renderInspector();
        renderTable();
        drawPlot();
      });
    });
  }

  function drawPlot() {
    const tc = getThemeColors();
    const W = Math.max(520, wrap.clientWidth || 760);
    const H = 348;
    const ctx = setupHiDpiCanvas(canvas, W, H);
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, W, H);

    const padL = 70;
    const padR = 20;
    const padT = 28;
    const padB = 38;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxYBytes = arenaBytes * 1.08;

    const xOf = (step) => padL + (step / Math.max(1, totalSteps)) * plotW;
    const yOf = (b) => padT + plotH - (b / maxYBytes) * plotH;

    // 1. Background phase bands: Forward | Backward | @recompute highlights
    if (fwdEnd > 0 && fwdEnd < totalSteps) {
      const fx = xOf(fwdEnd);
      ctx.fillStyle = tc.bandBwd;
      ctx.fillRect(fx, padT, padL + plotW - fx, plotH);

      ctx.strokeStyle = tc.outline;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(fx, padT);
      ctx.lineTo(fx, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = tc.textMuted;
      ctx.font = '600 10.5px var(--font-plain)';
      ctx.fillText('Forward Pass', padL + 8, padT + 14);
      ctx.fillText('Backward + @recompute', fx + 8, padT + 14);
    }

    recompRanges.forEach(([a, b]) => {
      const x1 = xOf(a);
      const x2 = xOf(b + 1);
      ctx.fillStyle = tc.bandRecomp;
      ctx.fillRect(x1, padT, Math.max(2, x2 - x1), plotH);
    });

    // 2. Grid lines
    ctx.font = '500 10.5px var(--font-mono)';
    for (let i = 0; i <= 4; i++) {
      const val = (arenaBytes * i) / 4;
      const y = yOf(val);
      ctx.strokeStyle = tc.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();
      ctx.fillStyle = tc.axis;
      ctx.textAlign = 'right';
      ctx.fillText(fmtBytes(val), padL - 8, y + 4);
    }

    ctx.textAlign = 'center';
    const xTicks = 6;
    for (let i = 0; i <= xTicks; i++) {
      const st = Math.round((totalSteps * i) / xTicks);
      const x = xOf(st);
      ctx.fillStyle = tc.axis;
      ctx.fillText(`#${st}`, x, padT + plotH + 16);
    }
    ctx.fillStyle = tc.textMuted;
    ctx.font = '600 11px var(--font-plain)';
    ctx.fillText('SSA Execution Step (fwd → @recompute → bwd)', padL + plotW / 2, H - 6);
    ctx.textAlign = 'left';

    // 3. Draw every live [birth, death] x [offset, offset + size] buffer rectangle
    const hitRects = [];
    slots.forEach((sl) => {
      if (state.kindFilter !== 'all' && sl.kind !== state.kindFilter) return;
      const x1 = xOf(sl.birth);
      const x2 = xOf(sl.death + 1);
      const yBottom = yOf(sl.offset);
      const yTop = yOf(sl.offset + sl.size_bytes);
      const rw = Math.max(2, x2 - x1);
      const rh = Math.max(1.5, yBottom - yTop);
      const isSel = state.selected && state.selected.val_id === sl.val_id;

      ctx.fillStyle = KIND_COLORS[sl.kind] || '#1a73e8';
      ctx.globalAlpha = isSel ? 0.96 : 0.72;
      ctx.fillRect(x1, yTop, rw, rh);
      ctx.globalAlpha = 1;

      if (isSel || (rw > 18 && rh > 10)) {
        ctx.strokeStyle = isSel ? tc.text : tc.dark ? 'rgba(0,0,0,0.45)' : 'rgba(255,255,255,0.65)';
        ctx.lineWidth = isSel ? 2 : 0.75;
        ctx.strokeRect(x1, yTop, rw, rh);
      }

      if (rw > 56 && rh > 14) {
        ctx.fillStyle = '#ffffff';
        ctx.font = '600 10px var(--font-mono)';
        ctx.fillText(`${sl.name} (${fmtBytes(sl.size_bytes)})`, x1 + 4, yTop + 11, rw - 8);
      }

      hitRects.push({ sl, x: x1, y: yTop, w: rw, h: rh });
    });

    // 4. Optional live-memory bytes curve
    if (state.showLiveCurve && liveCurve.length > 1) {
      ctx.strokeStyle = tc.dark ? '#ffffff' : '#1f1f1f';
      ctx.lineWidth = 1.6;
      ctx.globalAlpha = 0.75;
      ctx.beginPath();
      liveCurve.forEach(([st, bytes], idx) => {
        const x = xOf(st);
        const y = yOf(bytes);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    // 5. Peak Static Arena Horizontal Line + Reuse Callout
    const peakY = yOf(arenaBytes);
    ctx.strokeStyle = '#d93025';
    ctx.lineWidth = 1.8;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, peakY);
    ctx.lineTo(padL + plotW, peakY);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = '#d93025';
    ctx.font = '700 11px var(--font-mono)';
    ctx.textAlign = 'right';
    ctx.fillText(
      `Peak Arena: ${fmtBytes(arenaBytes)} (${Number(data.reuse_ratio || 1).toFixed(2)}× vs ${fmtBytes(data.naive_activation_bytes)} naive)`,
      padL + plotW - 4,
      peakY - 6
    );
    ctx.textAlign = 'left';

    // Outer border
    ctx.strokeStyle = tc.outline;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    state.hitRects = hitRects;
  }

  function hitTest(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    for (let i = state.hitRects.length - 1; i >= 0; i--) {
      const r = state.hitRects[i];
      if (mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h) return r.sl;
    }
    return null;
  }

  canvas.addEventListener('mousemove', (e) => {
    const sl = hitTest(e.clientX, e.clientY);
    if (sl) {
      showTooltip(
        e.clientX,
        e.clientY,
        `<div class="tt-title">%${sl.val_id}: ${escHtml(sl.name)}</div>
         <div class="tt-row"><span class="tt-k">Shape</span><span class="tt-v">${escHtml(sl.dtype)}[${(sl.shape || []).join(', ')}]</span></div>
         <div class="tt-row"><span class="tt-k">Offset</span><span class="tt-v">${fmtBytes(sl.offset)} &rarr; ${fmtBytes(sl.offset + sl.size_bytes)}</span></div>
         <div class="tt-row"><span class="tt-k">Size</span><span class="tt-v">${fmtBytes(sl.size_bytes)}</span></div>
         <div class="tt-row"><span class="tt-k">Lifetime</span><span class="tt-v">SSA #${sl.birth} &rarr; #${sl.death} (${sl.lifespan} ops)</span></div>`
      );
    } else {
      hideTooltip();
    }
  });
  canvas.addEventListener('mouseleave', hideTooltip);
  canvas.addEventListener('click', (e) => {
    const sl = hitTest(e.clientX, e.clientY);
    if (sl) {
      state.selected = sl;
      renderInspector();
      renderTable();
      drawPlot();
    }
  });

  container.querySelectorAll('#mem-kind-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('#mem-kind-pills .pill-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.kindFilter = btn.dataset.kind;
      drawPlot();
    });
  });

  const liveBtn = container.querySelector('#btn-live-curve');
  liveBtn.addEventListener('click', () => {
    state.showLiveCurve = !state.showLiveCurve;
    liveBtn.classList.toggle('active', state.showLiveCurve);
    drawPlot();
  });

  renderInspector();
  renderTable();
  drawPlot();
}
