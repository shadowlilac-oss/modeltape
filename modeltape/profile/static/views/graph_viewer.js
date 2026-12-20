/* Model Graph: pan/zoom hierarchical collapsible DAG */

import { escHtml, getThemeColors, hideTooltip, showTooltip } from './format.js';
import { renderLegendHtml } from './graph/styles.js';
import { computeAbsoluteLayout, countVisibleOps } from './graph/layout.js';
import { renderGraphSvg, renderMinimapSvg } from './graph/renderer.js';
import { renderGraphInspector } from './graph/inspector.js';

function expandFirstInterestingLayer(scopesById, rootId, expandedSet) {
  const root = scopesById.get(rootId);
  const target = (root?.child_scope_ids || []).find((cid) => {
    const s = scopesById.get(cid);
    return s && (s.kind === 'layer' || s.kind === 'loop' || s.kind === 'stage');
  });
  if (!target) return null;
  expandedSet.add(target);
  const tScope = scopesById.get(target);
  if (tScope?.child_scope_ids?.length) {
    const sub0 = tScope.child_scope_ids[0];
    expandedSet.add(sub0);
    const subScope = scopesById.get(sub0);
    if (subScope?.child_scope_ids?.length) {
      expandedSet.add(subScope.child_scope_ids[0]);
    }
  }
  return target;
}

export function renderGraphViewer(container, data) {
  const scopesById = new Map((data.scopes || []).map((s) => [s.id, s]));
  const nodesById = new Map((data.nodes || []).map((n) => [n.id, n]));
  const nodesByUid = new Map((data.nodes || []).map((n) => [n.uid, n]));
  const rootId = data.root_scope_id || data.model_name;
  const allEdges = data.edges || [];
  const inputs = data.inputs || [];
  const outputs = data.outputs || [];

  const sp = new URLSearchParams(window.location.search);
  const initBwd = sp.get('bwd') === '1';
  const initColor = ['structure', 'heat', 'precision', 'fusions', 'stream'].includes(sp.get('color')) ? sp.get('color') : 'structure';
  const initExpand = sp.get('expand') || '';
  const fsum = data.fusions_summary || {};
  const fusionMetaParts = [];
  if (fsum.fused_nodes) fusionMetaParts.push(`${fsum.fused_nodes} fused ops`);
  if (fsum.horiz_gemms) fusionMetaParts.push(`${fsum.horiz_gemms} horiz GEMMs`);
  if (fsum.qcache_edges) fusionMetaParts.push(`${fsum.qcache_edges} qcache edges`);
  if (fsum.inplace_edges) fusionMetaParts.push(`${fsum.inplace_edges} in-place`);
  const fusionMeta = fusionMetaParts.length ? ` · ${fusionMetaParts.join(' · ')}` : '';

  const state = {
    includeBwd: initBwd,
    colorBy: initColor,
    search: '',
    expanded: new Set([rootId]),
    selected: null,
    panX: 40,
    panY: 24,
    scale: 1,
    dragging: false,
    dragStartX: 0,
    dragStartY: 0,
    dragPanX: 0,
    dragPanY: 0,
    layout: null,
  };

  if (initExpand === 'all') {
    scopesById.forEach((_, sid) => state.expanded.add(sid));
  } else if (initExpand === '1') {
    expandFirstInterestingLayer(scopesById, rootId, state.expanded);
  }

  const rootScope = scopesById.get(rootId);
  const defaultSelScope = rootScope?.child_scope_ids?.[1] || rootScope?.child_scope_ids?.[0];
  if (defaultSelScope && scopesById.has(defaultSelScope)) {
    state.selected = { type: 'scope', item: scopesById.get(defaultSelScope) };
  }

  container.classList.add('full-bleed');
  container.innerHTML = `
    <div class="view-bar" style="margin-bottom:8px">
      <div>
        <span class="view-title">Model Graph</span>
        <span class="view-meta mono">${escHtml(data.model_name || 'IRGraph')}${escHtml(fusionMeta)}</span>
      </div>
      <div class="toolbar-group">
        <div class="seg-group" id="gv-dir-pills">
          <button class="seg-btn ${initBwd ? '' : 'active'}" data-bwd="0">Fwd</button>
          <button class="seg-btn ${initBwd ? 'active' : ''}" data-bwd="1">Fwd + Bwd</button>
        </div>
        <label class="select-inline">
          <span>Color</span>
          <select id="gv-color-by">
            <option value="structure" ${initColor === 'structure' ? 'selected' : ''}>Structure</option>
            <option value="fusions" ${initColor === 'fusions' ? 'selected' : ''}>Fusions</option>
            <option value="heat" ${initColor === 'heat' ? 'selected' : ''}>Time</option>
            <option value="precision" ${initColor === 'precision' ? 'selected' : ''}>Precision</option>
            <option value="stream" ${initColor === 'stream' ? 'selected' : ''}>Stream</option>
          </select>
        </label>
        <input type="search" id="gv-search" class="search-input" placeholder="Find block / op">
        <button class="btn" id="gv-expand-1">Expand Layer</button>
        <button class="btn" id="gv-expand-all">Expand All</button>
        <button class="btn" id="gv-collapse-all">Collapse</button>
        <button class="btn" id="gv-fit">Fit</button>
      </div>
    </div>

    <div class="graph-workspace">
      <div class="graph-stage" id="gv-stage">
        <svg id="gv-svg" width="100%" height="100%"></svg>
        <div class="graph-legend-bar" id="gv-legend"></div>
        <div class="graph-minimap" id="gv-minimap"></div>
      </div>
      <aside class="panel graph-inspector" id="gv-inspector"></aside>
    </div>`;

  const stage = container.querySelector('#gv-stage');
  const svg = container.querySelector('#gv-svg');
  const legendBar = container.querySelector('#gv-legend');
  const minimap = container.querySelector('#gv-minimap');
  const inspector = container.querySelector('#gv-inspector');

  const layoutCtx = () => ({
    scopesById, nodesById, nodesByUid, rootId, allEdges, inputs, outputs,
    includeBwd: state.includeBwd,
    expanded: state.expanded,
  });

  function applyTransform() {
    const g = svg.querySelector('#gv-viewport');
    if (g) {
      g.setAttribute('transform', `translate(${state.panX.toFixed(1)},${state.panY.toFixed(1)}) scale(${state.scale.toFixed(3)})`);
    }
    renderMinimapSvg(minimap, stage, state, getThemeColors());
  }

  function fitView() {
    if (!state.layout) return;
    const sw = Math.max(300, stage.clientWidth || 800);
    const sh = Math.max(300, stage.clientHeight || 500);
    const sx = (sw - 48) / Math.max(1, state.layout.width + 120);
    const sy = (sh - 40) / Math.max(1, state.layout.height + 20);
    state.scale = Math.max(0.24, Math.min(1.12, Math.min(sx, sy)));
    state.panX = (sw - state.layout.width * state.scale) / 2;
    state.panY = Math.max(16, (sh - state.layout.height * state.scale) / 2);
    applyTransform();
  }

  function focusBox(boxId) {
    if (!state.layout) return;
    const b = state.layout.boxById.get(boxId);
    if (!b) return fitView();
    const sw = Math.max(300, stage.clientWidth || 800);
    const sh = Math.max(300, stage.clientHeight || 500);
    const sx = (sw - 72) / Math.max(260, b.w + 90);
    const sy = (sh - 64) / Math.max(260, b.h + 80);
    state.scale = Math.max(0.55, Math.min(1.08, Math.min(sx, sy)));
    state.panX = sw / 2 - (b.x + b.w / 2) * state.scale;
    state.panY = sh / 2 - (b.y + b.h / 2) * state.scale;
    applyTransform();
  }

  function refreshInspector() {
    const ctx = layoutCtx();
    renderGraphInspector(inspector, state.selected, state, (sid) => countVisibleOps(sid, ctx), (sid) => {
      if (state.expanded.has(sid)) state.expanded.delete(sid);
      else state.expanded.add(sid);
      renderGraph(true);
    });
  }

  function renderGraph(refit = false, focusTargetId = null) {
    const tc = getThemeColors();
    const lay = computeAbsoluteLayout(layoutCtx());
    state.layout = lay;
    const maxMs = Math.max(...lay.boxes.map((b) => (b.type === 'op' ? b.data.time_ms : b.data?.time_ms || 0)), 0.01);

    renderGraphSvg(svg, lay, state, maxMs, tc);
    legendBar.innerHTML = renderLegendHtml(state.colorBy, maxMs);

    svg.querySelectorAll('.gv-node').forEach((el) => {
      const box = lay.boxById.get(el.dataset.boxId);
      if (!box) return;
      el.addEventListener('click', (e) => {
        e.stopPropagation();
        const toggleEl = e.target.closest('.gv-toggle');
        if (toggleEl) {
          const sid = toggleEl.dataset.toggleScope;
          if (state.expanded.has(sid)) state.expanded.delete(sid);
          else state.expanded.add(sid);
          state.selected = { type: 'scope', item: scopesById.get(sid) };
          renderGraph(true);
          return;
        }
        if (box.type === 'scope_collapsed') {
          state.expanded.add(box.scopeId);
          state.selected = { type: 'scope', item: box.data };
          renderGraph(true);
        } else if (box.type === 'scope_expanded') {
          state.selected = { type: 'scope', item: box.data };
          renderGraph(false);
        } else {
          state.selected = { type: box.type, item: box.data };
          renderGraph(false);
        }
      });
      el.addEventListener('mousemove', (e) => {
        if (state.dragging) return;
        showTooltip(
          e.clientX,
          e.clientY,
          `<div class="tt-title">${escHtml(box.label)}</div>
           <div class="tt-row"><span class="tt-k">Info</span><span class="tt-v">${escHtml(box.sub || '')}</span></div>`
        );
      });
      el.addEventListener('mouseleave', hideTooltip);
    });

    refreshInspector();
    if (focusTargetId) focusBox(focusTargetId);
    else if (refit) fitView();
    else applyTransform();
  }

  stage.addEventListener('wheel', (e) => {
    e.preventDefault();
    const rect = stage.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const ns = Math.max(0.18, Math.min(2.5, state.scale * (e.deltaY > 0 ? 0.88 : 1.14)));
    const ratio = ns / state.scale;
    state.panX = mx - (mx - state.panX) * ratio;
    state.panY = my - (my - state.panY) * ratio;
    state.scale = ns;
    applyTransform();
  }, { passive: false });

  stage.addEventListener('mousedown', (e) => {
    if (e.target.closest('.gv-toggle')) return;
    state.dragging = true;
    state.dragStartX = e.clientX;
    state.dragStartY = e.clientY;
    state.dragPanX = state.panX;
    state.dragPanY = state.panY;
  });
  window.addEventListener('mousemove', (e) => {
    if (!state.dragging) return;
    state.panX = state.dragPanX + (e.clientX - state.dragStartX);
    state.panY = state.dragPanY + (e.clientY - state.dragStartY);
    applyTransform();
  });
  window.addEventListener('mouseup', () => { state.dragging = false; });

  container.querySelectorAll('#gv-dir-pills .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('#gv-dir-pills .seg-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.includeBwd = btn.dataset.bwd === '1';
      renderGraph(true);
    });
  });
  container.querySelector('#gv-color-by').addEventListener('change', (e) => { state.colorBy = e.target.value; renderGraph(false); });
  container.querySelector('#gv-search').addEventListener('input', (e) => { state.search = e.target.value; renderGraph(false); });
  container.querySelector('#gv-expand-1').addEventListener('click', () => {
    const target = expandFirstInterestingLayer(scopesById, rootId, state.expanded);
    if (target) {
      state.selected = { type: 'scope', item: scopesById.get(target) };
      renderGraph(false, `scope:${target}`);
    }
  });
  container.querySelector('#gv-expand-all').addEventListener('click', () => {
    scopesById.forEach((_, sid) => state.expanded.add(sid));
    renderGraph(true);
  });
  container.querySelector('#gv-collapse-all').addEventListener('click', () => {
    state.expanded.clear();
    state.expanded.add(rootId);
    renderGraph(true);
  });
  container.querySelector('#gv-fit').addEventListener('click', fitView);

  if (initExpand === '1') {
    const firstExp = [...state.expanded].find((sid) => sid !== rootId);
    renderGraph(false, firstExp ? `scope:${firstExp}` : null);
  } else {
    renderGraph(true);
  }
}
