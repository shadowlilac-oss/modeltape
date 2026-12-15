/* Tab 2: Op Profile / Kernel Stats — Collapsible .tape Hierarchy Tree + Sortable Kernel Table + Detail Inspector */

import {
  boundBadgeHtml,
  escHtml,
  fmtBytes,
  fmtFlops,
  fmtMs,
  phaseBadgeHtml,
  precisionBadgeHtml,
  spillBadgeHtml,
} from './format.js';

export function renderOpProfile(container, data) {
  const flatOps = data.flat_ops || [];
  const treeRoot = data.tree || null;
  const totalMs = data.total_gpu_ms || 0;

  const state = {
    view: 'split', // 'split' | 'tree' | 'table'
    phase: 'all',  // 'all' | 'fwd' | 'recompute' | 'bwd'
    search: '',
    scopeFilter: null,
    sortKey: 'time_ms',
    sortDir: -1,
    expanded: new Set(),
    selectedOp: flatOps[0] || null,
  };

  // Default expand top 2 levels of tree so user immediately sees layers.0 -> attn / ffn or prelude / core / coda!
  if (treeRoot) {
    state.expanded.add(treeRoot.id);
    (treeRoot.children || []).slice(0, 6).forEach((ch) => state.expanded.add(ch.id));
  }

  container.classList.remove('full-bleed');
  container.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">Op Profile &amp; SM121A Kernel Stats</h1>
        <p class="page-subtitle">Collapsible .tape block hierarchy &amp; per-kernel TFLOPS, GB/s, registers, 0-spill gate, SMEM &amp; boundness</p>
      </div>
      <div class="toolbar-group">
        <span class="chip chip-hw mono">Total GPU: ${fmtMs(totalMs)}</span>
        <span class="chip chip-mode mono">${flatOps.length} kernels</span>
      </div>
    </div>

    <div class="toolbar-row">
      <div class="toolbar-group">
        <div class="pill-group" id="op-phase-pills">
          <button class="pill-btn active" data-phase="all">All Phases</button>
          <button class="pill-btn" data-phase="fwd">Forward</button>
          <button class="pill-btn" data-phase="recompute">@recompute</button>
          <button class="pill-btn" data-phase="bwd">Backward</button>
        </div>
        <div class="pill-group" id="op-view-pills">
          <button class="pill-btn active" data-view="split">Hierarchy + Table</button>
          <button class="pill-btn" data-view="tree">Tree Only</button>
          <button class="pill-btn" data-view="table">Table Only</button>
        </div>
      </div>
      <div class="toolbar-group">
        <input type="search" id="op-search" class="search-input" placeholder="Filter op, scope, kernel…">
        <button class="btn" id="btn-tree-expand">Expand All</button>
        <button class="btn" id="btn-tree-collapse">Collapse</button>
        <button class="btn" id="btn-clear-scope" hidden>Clear Scope Filter</button>
      </div>
    </div>

    <div class="split-with-inspector">
      <div class="col-stack" id="op-main-col"></div>
      <aside class="card inspector-card" id="op-inspector"></aside>
    </div>
  `;

  const mainCol = container.querySelector('#op-main-col');
  const inspector = container.querySelector('#op-inspector');
  const clearScopeBtn = container.querySelector('#btn-clear-scope');

  function collectAllTreeIds(node, set) {
    if (!node) return;
    set.add(node.id);
    (node.children || []).forEach((c) => collectAllTreeIds(c, set));
  }

  function filteredOps() {
    const q = state.search.trim().toLowerCase();
    return flatOps
      .filter((o) => {
        if (state.phase !== 'all' && o.phase !== state.phase) return false;
        if (state.scopeFilter && !(o.scope === state.scopeFilter || o.scope.startsWith(state.scopeFilter + '/'))) return false;
        if (q) {
          const hay = `${o.name} ${o.op} ${o.scope} ${o.kernel} ${o.precision} ${o.boundness}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      })
      .sort((a, b) => {
        const av = a[state.sortKey];
        const bv = b[state.sortKey];
        if (typeof av === 'number' && typeof bv === 'number') return (av - bv) * state.sortDir;
        return String(av ?? '').localeCompare(String(bv ?? '')) * state.sortDir;
      });
  }

  function renderTreeRows(node, depth = 0) {
    if (!node) return '';
    const hasChildren = (node.children || []).length > 0;
    const isExp = state.expanded.has(node.id);
    const isSel = state.scopeFilter === node.id;
    let html = `
      <div class="tree-row ${isSel ? 'selected' : ''}" data-tree-id="${escHtml(node.id)}" data-has-ch="${hasChildren ? '1' : '0'}">
        <div class="tree-name-cell" style="padding-left:${depth * 18}px">
          <span class="tree-caret">${hasChildren ? (isExp ? '&#9662;' : '&#9656;') : '&bull;'}</span>
          <span class="tree-label">${escHtml(node.name)}</span>
          <span class="tree-count mono">(${node.op_count} ops)</span>
          ${node.recompute_ms > 0 ? `<span class="badge badge-recompute">@rc</span>` : ''}
        </div>
        <div class="pct-cell">
          <span class="pct-track"><span class="pct-fill" style="width:${Math.min(100, node.pct_time)}%"></span></span>
          <span class="mono">${node.pct_time.toFixed(1)}%</span>
        </div>
        <div class="num mono">${fmtMs(node.time_ms)}</div>
        <div class="num mono">${node.tflops.toFixed(1)} TF</div>
        <div class="num mono">${node.gbps.toFixed(0)} GB/s</div>
        <div>${precisionBadgeHtml(node.precision)}</div>
      </div>`;
    if (hasChildren && isExp) {
      node.children.forEach((c) => {
        html += renderTreeRows(c, depth + 1);
      });
    }
    return html;
  }

  function renderInspector() {
    const op = state.selectedOp;
    if (!op) {
      inspector.innerHTML = `<div class="empty-state" style="min-height:160px">Click any op row to inspect kernel details</div>`;
      return;
    }
    inspector.innerHTML = `
      <div class="card-header" style="margin-bottom:8px">
        <h3 class="card-title" style="word-break:break-word">${escHtml(op.name)}</h3>
        ${phaseBadgeHtml(op.phase)}
      </div>
      <div class="mono" style="font-size:11px;color:var(--mat-sys-on-surface-variant);margin-bottom:10px;word-break:break-all">${escHtml(op.scope)}</div>
      <div class="toolbar-group" style="margin-bottom:12px">
        ${precisionBadgeHtml(op.precision)}
        ${spillBadgeHtml(op.spills)}
        ${boundBadgeHtml(op.boundness)}
      </div>
      <table class="kv-table">
        <tr><td>Kernel Symbol</td><td class="mono" style="font-size:11px">${escHtml(op.kernel)}</td></tr>
        <tr><td>SASS Class</td><td class="mono">${escHtml(op.sass_class)}</td></tr>
        <tr><td>GPU Time</td><td class="mono">${fmtMs(op.time_ms)} (${op.pct_time.toFixed(2)}%)</td></tr>
        <tr><td>Achieved Perf</td><td class="mono">${op.tflops.toFixed(2)} TFLOPS</td></tr>
        <tr><td>Memory BW</td><td class="mono">${op.gbps.toFixed(1)} GB/s</td></tr>
        <tr><td>Arith. Intensity</td><td class="mono">${op.ai.toFixed(1)} FLOP/B</td></tr>
        <tr><td>Roofline Eff.</td><td class="mono">${op.roofline_eff_pct.toFixed(1)}%</td></tr>
        <tr><td>FLOPs</td><td class="mono">${fmtFlops(op.flops)}</td></tr>
        <tr><td>Traffic</td><td class="mono">${fmtBytes(op.bytes)}</td></tr>
        <tr><td>Registers / SMEM</td><td class="mono">${op.regs} regs &middot; ${op.smem_kb} KB</td></tr>
        <tr><td>Stream</td><td class="mono">${escHtml(op.stream)}</td></tr>
      </table>
      ${
        op.in_shapes?.length
          ? `<div style="margin-top:12px">
               <div class="inspector-stat-label" style="margin-bottom:4px">Inputs</div>
               ${op.in_shapes.map((s) => `<span class="tensor-pill">${escHtml(s)}</span>`).join('')}
             </div>`
          : ''
      }
      ${
        op.out_shapes?.length
          ? `<div style="margin-top:10px">
               <div class="inspector-stat-label" style="margin-bottom:4px">Outputs</div>
               ${op.out_shapes.map((s) => `<span class="tensor-pill">${escHtml(s)}</span>`).join('')}
             </div>`
          : ''
      }
    `;
  }

  function redraw() {
    clearScopeBtn.hidden = !state.scopeFilter;
    const ops = filteredOps();
    let html = '';

    if (state.view === 'split' || state.view === 'tree') {
      const treeStyle = state.view === 'split' ? 'max-height:285px;overflow-y:auto;padding-right:4px' : '';
      html += `
        <section class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">.tape Block Hierarchy</h2>
              <span class="card-subtitle">Click arrow to expand/collapse &middot; click row to filter kernel table by block</span>
            </div>
            ${state.scopeFilter ? `<span class="chip chip-hw mono">Filtered: ${escHtml(state.scopeFilter)}</span>` : ''}
          </div>
          <div class="op-tree" style="${treeStyle}">
            <div class="tree-row" style="font-size:11px;font-weight:700;text-transform:uppercase;color:var(--mat-sys-on-surface-variant);background:var(--mat-sys-surface-container-low);cursor:default">
              <div>Block / Scope</div>
              <div style="text-align:right">% GPU</div>
              <div class="num">Time</div>
              <div class="num">TFLOPS</div>
              <div class="num">GB/s</div>
              <div>Prec</div>
            </div>
            ${renderTreeRows(treeRoot, 0)}
          </div>
        </section>`;
    }

    if (state.view === 'split' || state.view === 'table') {
      const sortArrow = (k) => (state.sortKey === k ? (state.sortDir < 0 ? ' &#9662;' : ' &#9652;') : '');
      const shown = ops.slice(0, 150);
      html += `
        <section class="card">
          <div class="card-header">
            <h2 class="card-title">Flat Kernel Stats (${ops.length} ops${ops.length > 150 ? ', showing top 150' : ''})</h2>
            <span class="card-subtitle">Click column header to sort</span>
          </div>
          <div class="table-wrap">
            <table class="data-table" id="kernel-table">
              <thead>
                <tr>
                  <th class="sortable" data-sort="name">Op / Kernel${sortArrow('name')}</th>
                  <th class="sortable" data-sort="phase">Phase${sortArrow('phase')}</th>
                  <th class="sortable" data-sort="precision">Prec${sortArrow('precision')}</th>
                  <th class="sortable num" data-sort="time_ms">Time${sortArrow('time_ms')}</th>
                  <th class="sortable num" data-sort="pct_time">% GPU${sortArrow('pct_time')}</th>
                  <th class="sortable num" data-sort="tflops">TFLOPS${sortArrow('tflops')}</th>
                  <th class="sortable num" data-sort="gbps">GB/s${sortArrow('gbps')}</th>
                  <th class="sortable num" data-sort="regs">Regs${sortArrow('regs')}</th>
                  <th class="sortable" data-sort="spills">Spills${sortArrow('spills')}</th>
                  <th class="sortable num" data-sort="smem_kb">SMEM${sortArrow('smem_kb')}</th>
                  <th class="sortable" data-sort="boundness">Bound${sortArrow('boundness')}</th>
                </tr>
              </thead>
              <tbody>
                ${shown
                  .map(
                    (o) => `
                  <tr class="op-row ${state.selectedOp && state.selectedOp.node_id === o.node_id ? 'selected' : ''}" data-nid="${o.node_id}" style="cursor:pointer">
                    <td>
                      <div style="font-weight:600">${escHtml(o.name)}</div>
                      <div class="mono" style="font-size:10.5px;color:var(--mat-sys-on-surface-variant)">${escHtml(o.scope)}</div>
                    </td>
                    <td>${phaseBadgeHtml(o.phase)}</td>
                    <td>${precisionBadgeHtml(o.precision)}</td>
                    <td class="num mono">${fmtMs(o.time_ms)}</td>
                    <td class="num">
                      <span class="pct-cell">
                        <span class="pct-track"><span class="pct-fill" style="width:${Math.min(100, o.pct_time)}%"></span></span>
                        <span class="mono">${o.pct_time.toFixed(1)}%</span>
                      </span>
                    </td>
                    <td class="num mono">${o.tflops.toFixed(1)}</td>
                    <td class="num mono">${o.gbps.toFixed(1)}</td>
                    <td class="num mono">${o.regs}</td>
                    <td>${spillBadgeHtml(o.spills)}</td>
                    <td class="num mono">${o.smem_kb.toFixed(0)} KB</td>
                    <td>${boundBadgeHtml(o.boundness)}</td>
                  </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>
        </section>`;
    }

    mainCol.innerHTML = html;

    // Bind tree interactions
    mainCol.querySelectorAll('.tree-row[data-tree-id]').forEach((row) => {
      row.addEventListener('click', (e) => {
        const id = row.dataset.treeId;
        const hasCh = row.dataset.hasCh === '1';
        if (e.target.closest('.tree-caret') && hasCh) {
          if (state.expanded.has(id)) state.expanded.delete(id);
          else state.expanded.add(id);
        } else {
          if (hasCh) {
            if (state.expanded.has(id)) state.expanded.delete(id);
            else state.expanded.add(id);
          }
          state.scopeFilter = state.scopeFilter === id ? null : id;
        }
        redraw();
      });
    });

    // Bind table sorting & row selection
    mainCol.querySelectorAll('#kernel-table th.sortable').forEach((th) => {
      th.addEventListener('click', () => {
        const key = th.dataset.sort;
        if (state.sortKey === key) state.sortDir *= -1;
        else {
          state.sortKey = key;
          state.sortDir = key === 'name' || key === 'phase' || key === 'boundness' ? 1 : -1;
        }
        redraw();
      });
    });

    mainCol.querySelectorAll('.op-row').forEach((tr) => {
      tr.addEventListener('click', () => {
        const nid = Number(tr.dataset.nid);
        state.selectedOp = flatOps.find((o) => o.node_id === nid) || state.selectedOp;
        redraw();
      });
    });

    renderInspector();
  }

  // Bind toolbar controls
  container.querySelectorAll('#op-phase-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('#op-phase-pills .pill-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.phase = btn.dataset.phase;
      redraw();
    });
  });

  container.querySelectorAll('#op-view-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('#op-view-pills .pill-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.view = btn.dataset.view;
      redraw();
    });
  });

  container.querySelector('#op-search').addEventListener('input', (e) => {
    state.search = e.target.value;
    redraw();
  });

  container.querySelector('#btn-tree-expand').addEventListener('click', () => {
    collectAllTreeIds(treeRoot, state.expanded);
    redraw();
  });

  container.querySelector('#btn-tree-collapse').addEventListener('click', () => {
    state.expanded.clear();
    if (treeRoot) state.expanded.add(treeRoot.id);
    redraw();
  });

  clearScopeBtn.addEventListener('click', () => {
    state.scopeFilter = null;
    redraw();
  });

  redraw();
}
