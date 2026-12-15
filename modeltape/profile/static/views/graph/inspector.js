/* Node & Scope side inspector panel for Model Graph Explorer */

import {
  escHtml,
  fmtBytes,
  fmtFlops,
  fmtMs,
  phaseBadgeHtml,
  precisionBadgeHtml,
  spillBadgeHtml,
} from '../format.js';

export function renderGraphInspector(inspectorEl, sel, state, countOpsFn, onToggleScope) {
  if (!sel) {
    inspectorEl.innerHTML = `<div class="empty-state" style="min-height:180px">Click any block or SSA op node to inspect tensor shapes, attributes &amp; SM121A timing</div>`;
    return;
  }

  if (sel.type === 'input' || sel.type === 'output') {
    const io = sel.item;
    inspectorEl.innerHTML = `
      <div class="card-header"><h3 class="card-title">${sel.type === 'input' ? 'Model Input' : 'Model Output'}</h3></div>
      <table class="kv-table">
        <tr><td>Name</td><td class="mono">${escHtml(io.name)}</td></tr>
        <tr><td>Shape</td><td class="mono">${escHtml(io.dtype)}[${(io.shape || []).join(', ')}]</td></tr>
        <tr><td>Value ID</td><td class="mono">%${io.val_id}</td></tr>
        ${io.nbytes ? `<tr><td>Size</td><td class="mono">${fmtBytes(io.nbytes)}</td></tr>` : ''}
      </table>`;
    return;
  }

  if (sel.type === 'scope') {
    const sc = sel.item;
    const isExp = state.expanded.has(sc.id);
    const opCnt = countOpsFn(sc.id);
    inspectorEl.innerHTML = `
      <div class="card-header" style="margin-bottom:6px">
        <h3 class="card-title">${escHtml(sc.label)}</h3>
        <button class="btn" id="gv-ins-toggle">${isExp ? 'Collapse' : 'Expand'}</button>
      </div>
      <div class="mono" style="font-size:11px;color:var(--mat-sys-on-surface-variant);margin-bottom:10px;word-break:break-all">${escHtml(sc.id)}</div>
      <div class="toolbar-group" style="margin-bottom:10px">
        <span class="chip chip-mode">${escHtml(sc.kind)}</span>
        ${precisionBadgeHtml(sc.precision)}
        ${sc.has_recompute ? `<span class="badge badge-recompute">@recompute</span>` : ''}
      </div>
      <table class="kv-table">
        <tr><td>Visible SSA Ops</td><td class="mono">${opCnt}</td></tr>
        <tr><td>Total GPU Time</td><td class="mono">${fmtMs(sc.time_ms)} (${sc.pct_time.toFixed(1)}%)</td></tr>
        <tr><td>Forward Time</td><td class="mono">${fmtMs(sc.fwd_time_ms)}</td></tr>
        <tr><td>Total FLOPs</td><td class="mono">${fmtFlops(sc.flops)}</td></tr>
        <tr><td>Memory Traffic</td><td class="mono">${fmtBytes(sc.bytes)}</td></tr>
        <tr><td>Stream</td><td class="mono">${escHtml(sc.stream)}</td></tr>
      </table>`;
    inspectorEl.querySelector('#gv-ins-toggle')?.addEventListener('click', () => onToggleScope(sc.id));
    return;
  }

  const nd = sel.item;
  const attrRows = Object.entries(nd.attrs || {})
    .map(
      ([k, v]) =>
        `<tr><td>${escHtml(k)}</td><td class="mono" style="font-size:11px">${escHtml(typeof v === 'object' ? JSON.stringify(v) : String(v))}</td></tr>`
    )
    .join('');

  inspectorEl.innerHTML = `
    <div class="card-header" style="margin-bottom:6px">
      <h3 class="card-title">${escHtml(nd.label)}</h3>
      ${phaseBadgeHtml(nd.phase)}
    </div>
    <div class="mono" style="font-size:11px;color:var(--mat-sys-on-surface-variant);margin-bottom:10px;word-break:break-all">${escHtml(nd.scope_id)}</div>
    <div class="toolbar-group" style="margin-bottom:10px">
      ${precisionBadgeHtml(nd.precision)}
      ${spillBadgeHtml(nd.spills)}
      <span class="chip chip-mode mono">${escHtml(nd.stream)}</span>
    </div>
    <table class="kv-table">
      <tr><td>OpKind / Node</td><td class="mono">${escHtml(nd.op)} (n${nd.id})</td></tr>
      <tr><td>Kernel</td><td class="mono" style="font-size:11px">${escHtml(nd.kernel)}</td></tr>
      <tr><td>GPU Time</td><td class="mono">${fmtMs(nd.time_ms)} (${nd.pct_time.toFixed(2)}%)</td></tr>
      <tr><td>TFLOPS / GB/s</td><td class="mono">${nd.tflops.toFixed(1)} TF / ${nd.gbps.toFixed(0)} GB/s</td></tr>
      <tr><td>Regs / SMEM</td><td class="mono">${nd.regs}r / ${nd.smem_kb} KB</td></tr>
      ${attrRows}
    </table>
    <div style="margin-top:12px">
      <div class="inspector-stat-label" style="margin-bottom:4px">Inputs (${(nd.inputs || []).length})</div>
      ${(nd.inputs || [])
        .map((iv) => `<span class="tensor-pill">${escHtml(iv.name)}: ${escHtml(iv.dtype)}[${(iv.shape || []).join(',')}]${iv.is_param ? ' (param)' : ''}</span>`)
        .join('')}
    </div>
    <div style="margin-top:10px">
      <div class="inspector-stat-label" style="margin-bottom:4px">Outputs (${(nd.outputs || []).length})</div>
      ${(nd.outputs || [])
        .map((ov) => `<span class="tensor-pill">${escHtml(ov.name)}: ${escHtml(ov.dtype)}[${(ov.shape || []).join(',')}]${ov.arena_offset != null ? ` @${fmtBytes(ov.arena_offset)}` : ''}</span>`)
        .join('')}
    </div>`;
}
