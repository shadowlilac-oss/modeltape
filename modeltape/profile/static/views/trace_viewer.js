/* Trace Viewer: zoomable/pannable multi-row GPU/CPU timeline grouped by Category, Block, or Stream */

import { escHtml, fmtMs, hideTooltip, showTooltip } from './format.js';
import { drawTimelineCanvas } from './trace/canvas.js';
import { renderTraceInspector } from './trace/inspector.js';
import { GUTTER_W } from './trace/layout.js';

export function renderTraceViewer(container, data) {
  const spans = data.spans || [];
  const totalWall = Math.max(
    Number(data.wall_ms || 0),
    ...spans.map((s) => Number(s.start_ms || 0) + Number(s.dur_ms || 0)),
    0.1
  );

  const spUrl = new URLSearchParams(window.location.search);
  const initGroup = ['category', 'block', 'stream'].includes(spUrl.get('group')) ? spUrl.get('group') : 'category';

  const state = {
    viewStart: 0,
    viewEnd: totalWall * 1.02,
    search: '',
    phaseFilter: 'all',
    groupBy: initGroup,
    selected: spans[0] || null,
    dragging: false,
    dragStartX: 0,
    dragViewStart: 0,
    dragViewEnd: 0,
    hitBoxes: [],
    rows: [],
  };

  container.classList.add('full-bleed');
  container.innerHTML = `
    <div class="view-bar" style="margin-bottom:8px">
      <div>
        <span class="view-title">Trace Viewer</span>
        <span class="view-meta mono">step ${data.step_idx ?? 0} &middot; wall ${fmtMs(data.wall_ms)} &middot; gpu ${fmtMs(data.gpu_active_ms)}</span>
      </div>
      <div class="toolbar-group">
        <div class="seg-group" id="tr-group-pills" title="Group swimlane rows by">
          <button class="seg-btn ${initGroup === 'category' ? 'active' : ''}" data-group="category">Category</button>
          <button class="seg-btn ${initGroup === 'block' ? 'active' : ''}" data-group="block">Block</button>
          <button class="seg-btn ${initGroup === 'stream' ? 'active' : ''}" data-group="stream">Stream</button>
        </div>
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
        <span class="legend-item"><span class="legend-dot" style="background:#e37400"></span>Attention</span>
        <span class="legend-item"><span class="legend-dot" style="background:#00897b"></span>Linear / IO</span>
        <span class="legend-item"><span class="legend-dot" style="background:#9334e6"></span>MoE</span>
        <span class="legend-item"><span class="legend-dot" style="background:#d93025"></span>Loss / CE</span>
        <span class="legend-item"><span class="legend-dot" style="background:#f29900"></span>@rc</span>
        <span class="legend-item"><span class="legend-dot" style="background:#188038"></span>Norm / RoPE</span>
        <span class="legend-item"><span class="legend-dot" style="background:#5f6368"></span>Elementwise</span>
        <span class="legend-item"><span class="legend-dot" style="background:#c2185b"></span>COMM</span>
      </div>
      <div class="canvas-frame" style="height:42px;flex:0 0 42px" id="tr-minimap-wrap">
        <canvas id="tr-minimap"></canvas>
      </div>
      <div class="canvas-frame" style="height:26px;flex:0 0 26px;border-bottom:none;border-radius:var(--radius-sm,4px) var(--radius-sm,4px) 0 0" id="tr-ruler-wrap">
        <canvas id="tr-ruler"></canvas>
      </div>
      <div class="canvas-frame trace-canvas-wrap" id="tr-canvas-wrap" style="overflow-y:auto;overflow-x:hidden;border-radius:0 0 var(--radius-sm,4px) var(--radius-sm,4px)">
        <canvas id="tr-canvas" style="display:block"></canvas>
      </div>
      <section class="panel trace-inspector" id="tr-inspector"></section>
    </div>
  `;

  const dom = {
    mainWrap: container.querySelector('#tr-canvas-wrap'),
    canvas: container.querySelector('#tr-canvas'),
    rulerCanvas: container.querySelector('#tr-ruler'),
    mmWrap: container.querySelector('#tr-minimap-wrap'),
    mmCanvas: container.querySelector('#tr-minimap'),
    inspector: container.querySelector('#tr-inspector'),
  };
  const { canvas, inspector } = dom;

  function drawTimeline() {
    drawTimelineCanvas(dom, spans, state, totalWall);
  }

  function renderInspector() {
    renderTraceInspector(inspector, state.selected);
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
    if (e.shiftKey) return; // allow Shift+wheel vertical scroll if needed, or zoom on ctrl/normal wheel
    if (Math.abs(e.deltaY) > 0 && !e.altKey) {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left - GUTTER_W) / Math.max(1, rect.width - GUTTER_W)));
      zoom(e.deltaY > 0 ? 1.25 : 0.8, ratio);
    }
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
         <div class="tt-row"><span class="tt-k">Category</span><span class="tt-v">${escHtml(sp.category || sp.lane)}</span></div>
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
  container.querySelectorAll('#tr-group-pills .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('#tr-group-pills .seg-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.groupBy = btn.dataset.group;
      drawTimeline();
    });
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
