/* Trace Viewer: zoomable/pannable multi-lane GPU/CPU timeline */

import {
  CATEGORY_COLORS,
  escHtml,
  fmtBytes,
  fmtFlops,
  fmtMs,
  getThemeColors,
  hideTooltip,
  phaseBadgeHtml,
  precisionBadgeHtml,
  setupHiDpiCanvas,
  showTooltip,
  spillBadgeHtml,
} from './format.js';

const LANE_META = [
  { id: 'StreamId.COMPUTE', title: 'COMPUTE', sub: 'GPU' },
  { id: 'StreamId.COMM', title: 'COMM', sub: 'GPU' },
  { id: 'StreamId.IO', title: 'IO', sub: 'GPU' },
  { id: 'Optimizer', title: 'Optimizer', sub: 'GPU' },
  { id: 'DataLoader', title: 'DataLoader', sub: 'Host' },
];

export function renderTraceViewer(container, data) {
  const spans = data.spans || [];
  const totalWall = Math.max(
    Number(data.wall_ms || 0),
    ...spans.map((s) => Number(s.start_ms || 0) + Number(s.dur_ms || 0)),
    0.1
  );

  const state = {
    viewStart: 0,
    viewEnd: totalWall * 1.02,
    search: '',
    phaseFilter: 'all',
    selected: spans[0] || null,
    dragging: false,
    dragStartX: 0,
    dragViewStart: 0,
    dragViewEnd: 0,
    hitBoxes: [],
  };

  container.classList.add('full-bleed');
  container.innerHTML = `
    <div class="view-bar" style="margin-bottom:8px">
      <div>
        <span class="view-title">Trace Viewer</span>
        <span class="view-meta mono">step ${data.step_idx ?? 0} &middot; wall ${fmtMs(data.wall_ms)} &middot; gpu ${fmtMs(data.gpu_active_ms)}</span>
      </div>
      <div class="toolbar-group">
        <div class="seg-group" id="tr-phase-pills">
          <button class="seg-btn active" data-phase="all">All</button>
          <button class="seg-btn" data-phase="fwd">Fwd</button>
          <button class="seg-btn" data-phase="recompute">@rc</button>
          <button class="seg-btn" data-phase="bwd">Bwd</button>
        </div>
        <input type="search" id="tr-search" class="search-input" placeholder="Find op / scope">
        <button class="btn" id="tr-zoom-in">+</button>
        <button class="btn" id="tr-zoom-out">&minus;</button>
        <button class="btn" id="tr-reset">Fit</button>
      </div>
    </div>

    <div class="trace-workspace">
      <div class="legend-grid" style="margin-top:0">
        <span class="legend-item"><span class="legend-dot" style="background:#1a73e8"></span>GEMM</span>
        <span class="legend-item"><span class="legend-dot" style="background:#e37400"></span>Attn / Optim</span>
        <span class="legend-item"><span class="legend-dot" style="background:#00897b"></span>Linear / IO</span>
        <span class="legend-item"><span class="legend-dot" style="background:#9334e6"></span>MoE</span>
        <span class="legend-item"><span class="legend-dot" style="background:#d93025"></span>Loss / CE</span>
        <span class="legend-item"><span class="legend-dot" style="background:#f29900"></span>@rc</span>
        <span class="legend-item"><span class="legend-dot" style="background:#188038"></span>Norm / RoPE</span>
        <span class="legend-item"><span class="legend-dot" style="background:#c2185b"></span>COMM</span>
      </div>
      <div class="canvas-frame" style="height:40px;flex:0 0 40px" id="tr-minimap-wrap">
        <canvas id="tr-minimap"></canvas>
      </div>
      <div class="canvas-frame trace-canvas-wrap" id="tr-canvas-wrap">
        <canvas id="tr-canvas"></canvas>
      </div>
      <section class="panel trace-inspector" id="tr-inspector"></section>
    </div>
  `;

  const mainWrap = container.querySelector('#tr-canvas-wrap');
  const canvas = container.querySelector('#tr-canvas');
  const mmWrap = container.querySelector('#tr-minimap-wrap');
  const mmCanvas = container.querySelector('#tr-minimap');
  const inspector = container.querySelector('#tr-inspector');

  const GUTTER_W = 140;
  const RULER_H = 26;

  function spanColor(sp) {
    if (sp.phase === 'recompute') return '#f29900';
    if (sp.lane === 'StreamId.COMM') return '#c2185b';
    if (sp.lane === 'StreamId.IO') return '#00897b';
    if (sp.lane === 'Optimizer') return '#e37400';
    if (sp.lane === 'DataLoader') return '#00796b';
    return CATEGORY_COLORS[sp.category] || '#1a73e8';
  }

  function renderInspector() {
    const sp = state.selected;
    if (!sp) {
      inspector.innerHTML = `<div class="panel-meta">No span selected</div>`;
      return;
    }
    inspector.innerHTML = `
      <div class="panel-header" style="margin-bottom:6px">
        <div style="display:flex;align-items:center;gap:8px;min-width:0">
          <strong style="font-size:12.5px">${escHtml(sp.name)}</strong>
          ${phaseBadgeHtml(sp.phase)}
          ${precisionBadgeHtml(sp.precision)}
          ${spillBadgeHtml(sp.spills)}
        </div>
        <span class="mono" style="font-size:11px;color:var(--mat-sys-on-surface-variant)">${escHtml(sp.scope)}</span>
      </div>
      <div class="inspector-grid">
        <div><div class="inspector-stat-label">Lane</div><div class="inspector-stat-val">${escHtml(sp.lane)}</div></div>
        <div><div class="inspector-stat-label">Range</div><div class="inspector-stat-val">${fmtMs(sp.start_ms)} &rarr; ${fmtMs(sp.start_ms + sp.dur_ms)}</div></div>
        <div><div class="inspector-stat-label">Duration</div><div class="inspector-stat-val">${fmtMs(sp.dur_ms)}</div></div>
        <div><div class="inspector-stat-label">Perf</div><div class="inspector-stat-val">${Number(sp.tflops || 0).toFixed(2)} TF</div></div>
        <div><div class="inspector-stat-label">Bandwidth</div><div class="inspector-stat-val">${Number(sp.gbps || 0).toFixed(1)} GB/s</div></div>
        <div><div class="inspector-stat-label">Kernel</div><div class="inspector-stat-val" style="font-size:11px">${escHtml(sp.kernel)} (${sp.regs}r/${sp.smem_kb}KB)</div></div>
        <div><div class="inspector-stat-label">FLOPs / Bytes</div><div class="inspector-stat-val">${fmtFlops(sp.flops)} / ${fmtBytes(sp.bytes)}</div></div>
        <div><div class="inspector-stat-label">Shapes</div><div class="inspector-stat-val" style="font-size:11px">${sp.shapes?.length ? escHtml(sp.shapes.join(', ')) : '-'}</div></div>
      </div>
    `;
  }

  function drawMinimap() {
    const tc = getThemeColors();
    const W = Math.max(300, mmWrap.clientWidth || 800);
    const H = 38;
    const ctx = setupHiDpiCanvas(mmCanvas, W, H);
    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, W, H);

    const plotW = W - GUTTER_W - 8;
    ctx.fillStyle = tc.surfaceLow;
    ctx.fillRect(0, 0, GUTTER_W, H);
    ctx.fillStyle = tc.textMuted;
    ctx.font = '500 10.5px var(--font-plain)';
    ctx.fillText('Timeline', 10, 22);

    const scale = plotW / Math.max(1e-6, totalWall * 1.02);
    const laneH = (H - 6) / LANE_META.length;
    const laneIdx = new Map(LANE_META.map((l, i) => [l.id, i]));
    spans.forEach((sp) => {
      const li = laneIdx.get(sp.lane) ?? 0;
      const x = GUTTER_W + sp.start_ms * scale;
      const w = Math.max(1.2, sp.dur_ms * scale);
      ctx.fillStyle = spanColor(sp);
      ctx.globalAlpha = 0.85;
      ctx.fillRect(x, 3 + li * laneH, w, Math.max(3, laneH - 2));
    });
    ctx.globalAlpha = 1.0;

    const vx1 = GUTTER_W + state.viewStart * scale;
    const vx2 = GUTTER_W + state.viewEnd * scale;
    ctx.fillStyle = tc.dark ? 'rgba(168,199,250,0.18)' : 'rgba(11,87,208,0.14)';
    ctx.fillRect(vx1, 1, Math.max(4, vx2 - vx1), H - 2);
    ctx.strokeStyle = tc.primary;
    ctx.lineWidth = 1.25;
    ctx.strokeRect(vx1, 1, Math.max(4, vx2 - vx1), H - 2);
  }

  function drawTimeline() {
    const tc = getThemeColors();
    const W = Math.max(500, mainWrap.clientWidth || 900);
    const H = Math.max(300, mainWrap.clientHeight || 350);
    const ctx = setupHiDpiCanvas(canvas, W, H);

    ctx.fillStyle = tc.bg;
    ctx.fillRect(0, 0, W, H);

    const plotW = Math.max(100, W - GUTTER_W - 10);
    const viewDur = Math.max(1e-4, state.viewEnd - state.viewStart);
    const xOf = (ms) => GUTTER_W + ((ms - state.viewStart) / viewDur) * plotW;

    ctx.fillStyle = tc.surfaceLow;
    ctx.fillRect(0, 0, W, RULER_H);
    ctx.strokeStyle = tc.outline;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, RULER_H);
    ctx.lineTo(W, RULER_H);
    ctx.stroke();

    const targetTicks = Math.max(4, Math.floor(plotW / 110));
    const rawStep = viewDur / targetTicks;
    const mag = 10 ** Math.floor(Math.log10(rawStep));
    const norm = rawStep / mag;
    const niceStep = (norm < 1.5 ? 1 : norm < 3.5 ? 2 : norm < 7.5 ? 5 : 10) * mag;
    const firstTick = Math.ceil(state.viewStart / niceStep) * niceStep;

    ctx.font = '400 10px var(--font-mono)';
    for (let t = firstTick; t <= state.viewEnd; t += niceStep) {
      const x = xOf(t);
      if (x < GUTTER_W || x > W - 44) continue;
      ctx.strokeStyle = tc.grid;
      ctx.beginPath();
      ctx.moveTo(x, RULER_H);
      ctx.lineTo(x, H);
      ctx.stroke();

      ctx.strokeStyle = tc.axis;
      ctx.beginPath();
      ctx.moveTo(x, RULER_H - 5);
      ctx.lineTo(x, RULER_H);
      ctx.stroke();

      ctx.fillStyle = tc.axis;
      ctx.fillText(fmtMs(t), x + 4, RULER_H - 8);
    }

    const laneH = (H - RULER_H) / LANE_META.length;
    const laneCounts = new Map(LANE_META.map((l) => [l.id, 0]));
    spans.forEach((sp) => laneCounts.set(sp.lane, (laneCounts.get(sp.lane) || 0) + 1));

    LANE_META.forEach((lane, i) => {
      const y = RULER_H + i * laneH;
      if (i % 2 === 1) {
        ctx.fillStyle = tc.dark ? 'rgba(255,255,255,0.018)' : 'rgba(11,87,208,0.018)';
        ctx.fillRect(GUTTER_W, y, W - GUTTER_W, laneH);
      }
      ctx.strokeStyle = tc.grid;
      ctx.beginPath();
      ctx.moveTo(0, y + laneH);
      ctx.lineTo(W, y + laneH);
      ctx.stroke();

      ctx.fillStyle = tc.surface;
      ctx.fillRect(0, y, GUTTER_W, laneH - 1);
      ctx.fillStyle = tc.text;
      ctx.font = '600 11.5px var(--font-plain)';
      ctx.fillText(lane.title, 10, y + laneH * 0.45);
      ctx.fillStyle = tc.textMuted;
      ctx.font = '400 10px var(--font-mono)';
      const cnt = laneCounts.get(lane.id) || 0;
      ctx.fillText(`${lane.sub} (${cnt})`, 10, y + laneH * 0.72);
    });

    ctx.strokeStyle = tc.outline;
    ctx.beginPath();
    ctx.moveTo(GUTTER_W, 0);
    ctx.lineTo(GUTTER_W, H);
    ctx.stroke();

    const q = state.search.trim().toLowerCase();
    const laneIdx = new Map(LANE_META.map((l, i) => [l.id, i]));
    const hitBoxes = [];

    ctx.save();
    ctx.beginPath();
    ctx.rect(GUTTER_W, RULER_H, plotW + 10, H - RULER_H);
    ctx.clip();

    spans.forEach((sp) => {
      if (state.phaseFilter !== 'all' && sp.phase !== state.phaseFilter) return;
      const x1 = xOf(sp.start_ms);
      const x2 = xOf(sp.start_ms + sp.dur_ms);
      if (x2 < GUTTER_W || x1 > W) return;

      const li = laneIdx.get(sp.lane) ?? 0;
      const barPad = Math.max(5, laneH * 0.16);
      const by = RULER_H + li * laneH + barPad;
      const bh = Math.max(16, laneH - barPad * 2);
      const bx = Math.max(GUTTER_W, x1);
      const bw = Math.max(2, Math.min(W, x2) - bx);

      const matchesSearch = !q || `${sp.name} ${sp.op} ${sp.scope} ${sp.kernel}`.toLowerCase().includes(q);
      const isSel = state.selected && state.selected.id === sp.id;

      ctx.globalAlpha = matchesSearch ? 0.94 : 0.2;
      ctx.fillStyle = spanColor(sp);
      ctx.fillRect(bx, by, bw, bh);

      if (sp.phase === 'recompute' && bw > 6) {
        ctx.fillStyle = 'rgba(255,255,255,0.22)';
        ctx.fillRect(bx, by, bw, 3);
      }

      if (isSel) {
        ctx.globalAlpha = 1;
        ctx.strokeStyle = tc.text;
        ctx.lineWidth = 1.8;
        ctx.strokeRect(bx - 0.5, by - 0.5, bw + 1, bh + 1);
      }

      if (bw >= 34) {
        ctx.globalAlpha = matchesSearch ? 1 : 0.3;
        ctx.fillStyle = '#ffffff';
        ctx.font = '500 10.5px var(--font-plain)';
        const maxChars = Math.floor((bw - 8) / 6.5);
        const lbl = sp.name.length > maxChars ? sp.name.slice(0, Math.max(1, maxChars - 1)) + '…' : sp.name;
        ctx.fillText(lbl, bx + 4, by + bh * 0.64);
      }
      ctx.globalAlpha = 1;

      hitBoxes.push({ sp, x: bx, y: by, w: bw, h: bh });
    });

    ctx.restore();
    state.hitBoxes = hitBoxes;
    drawMinimap();
  }

  function hitTest(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    for (let i = state.hitBoxes.length - 1; i >= 0; i--) {
      const b = state.hitBoxes[i];
      if (mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h) return b.sp;
    }
    return null;
  }

  function zoom(factor, anchorRatio = 0.5) {
    const dur = state.viewEnd - state.viewStart;
    const newDur = Math.max(totalWall * 0.002, Math.min(totalWall * 1.15, dur * factor));
    const anchorT = state.viewStart + dur * anchorRatio;
    let ns = anchorT - newDur * anchorRatio;
    let ne = ns + newDur;
    if (ns < 0) {
      ns = 0;
      ne = Math.min(totalWall * 1.15, newDur);
    }
    state.viewStart = ns;
    state.viewEnd = ne;
    drawTimeline();
  }

  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left - GUTTER_W) / Math.max(1, rect.width - GUTTER_W)));
    zoom(e.deltaY > 0 ? 1.25 : 0.8, ratio);
  }, { passive: false });

  canvas.addEventListener('mousedown', (e) => {
    state.dragging = true;
    state.dragStartX = e.clientX;
    state.dragViewStart = state.viewStart;
    state.dragViewEnd = state.viewEnd;
  });

  window.addEventListener('mouseup', () => {
    state.dragging = false;
  });

  canvas.addEventListener('mousemove', (e) => {
    if (state.dragging) {
      const rect = canvas.getBoundingClientRect();
      const dx = e.clientX - state.dragStartX;
      const dur = state.dragViewEnd - state.dragViewStart;
      const dt = -(dx / Math.max(1, rect.width - GUTTER_W)) * dur;
      let ns = Math.max(0, state.dragViewStart + dt);
      let ne = ns + dur;
      if (ne > totalWall * 1.15) {
        ne = totalWall * 1.15;
        ns = Math.max(0, ne - dur);
      }
      state.viewStart = ns;
      state.viewEnd = ne;
      hideTooltip();
      drawTimeline();
      return;
    }
    const sp = hitTest(e.clientX, e.clientY);
    if (sp) {
      showTooltip(
        e.clientX,
        e.clientY,
        `<div class="tt-title">${escHtml(sp.name)}</div>
         <div class="tt-row"><span class="tt-k">Lane</span><span class="tt-v">${escHtml(sp.lane)}</span></div>
         <div class="tt-row"><span class="tt-k">Dur</span><span class="tt-v">${fmtMs(sp.dur_ms)}</span></div>
         <div class="tt-row"><span class="tt-k">Perf / BW</span><span class="tt-v">${Number(sp.tflops).toFixed(1)} TF / ${Number(sp.gbps).toFixed(0)} GB/s</span></div>
         <div class="tt-row"><span class="tt-k">Scope</span><span class="tt-v">${escHtml(sp.scope)}</span></div>`
      );
    } else {
      hideTooltip();
    }
  });

  canvas.addEventListener('mouseleave', hideTooltip);
  canvas.addEventListener('click', (e) => {
    if (Math.abs(e.clientX - state.dragStartX) > 4) return;
    const sp = hitTest(e.clientX, e.clientY);
    if (sp) {
      state.selected = sp;
      renderInspector();
      drawTimeline();
    }
  });

  container.querySelector('#tr-zoom-in').addEventListener('click', () => zoom(0.65));
  container.querySelector('#tr-zoom-out').addEventListener('click', () => zoom(1.45));
  container.querySelector('#tr-reset').addEventListener('click', () => {
    state.viewStart = 0;
    state.viewEnd = totalWall * 1.02;
    drawTimeline();
  });
  container.querySelector('#tr-search').addEventListener('input', (e) => {
    state.search = e.target.value;
    drawTimeline();
  });
  container.querySelectorAll('#tr-phase-pills .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('#tr-phase-pills .seg-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.phaseFilter = btn.dataset.phase;
      drawTimeline();
    });
  });

  renderInspector();
  drawTimeline();
}
