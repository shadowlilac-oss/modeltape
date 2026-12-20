/* Node & scope inspector panel for Model Graph */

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
    inspectorEl.innerHTML = `<div class="empty-state" style="min-height:120px">No node selected</div>`;
    return;
  }

  if (sel.type === 'input' || sel.type === 'output') {
    const io = sel.item;
    inspectorEl.innerHTML = `
      <div class="panel-header"><h3 class="panel-title">${sel.type === 'input' ? 'Input' : 'Output'}</h3></div>
      <table class="kv-table">
        <tr><td>Name</td><td class="mono">${escHtml(io.name)}</td></tr>
        <tr><td>Shape</td><td class="mono">${escHtml(io.dtype)}[${(io.shape || []).join(', ')}]</td></tr>
        <tr><td>Value</td><td class="mono">%${io.val_id}</td></tr>
        ${io.nbytes ? `<tr><td>Size</td><td class="mono">${fmtBytes(io.nbytes)}</td></tr>` : ''}
      </table>`;
    return;
  }

  if (sel.type === 'scope') {
    const sc = sel.item;
    const isExp = state.expanded.has(sc.id);
    const opCnt = countOpsFn(sc.id);
    inspectorEl.innerHTML = `
      <div class="panel-header" style="margin-bottom:4px">
        <h3 class="panel-title">${escHtml(sc.label)}</h3>
        <button class="btn" id="gv-ins-toggle">${isExp ? 'Collapse' : 'Expand'}</button>
      </div>
      <div class="mono" style="font-size:11px;color:var(--mat-sys-on-surface-variant);margin-bottom:8px;word-break:break-all">${escHtml(sc.id)}</div>
      <table class="kv-table">
        <tr><td>Kind</td><td class="mono">${escHtml(sc.kind)}${sc.has_recompute ? ' (@rc)' : ''}</td></tr>
        <tr><td>Precision</td><td>${precisionBadgeHtml(sc.precision)}</td></tr>
        <tr><td>Visible Ops</td><td class="mono">${opCnt}${sc.fused_count ? ` (${sc.fused_count} fused)` : ''}</td></tr>
        <tr><td>GPU Time</td><td class="mono">${fmtMs(sc.time_ms)} (${sc.pct_time.toFixed(1)}%)</td></tr>
        <tr><td>Fwd Time</td><td class="mono">${fmtMs(sc.fwd_time_ms)}</td></tr>
        <tr><td>FLOPs</td><td class="mono">${fmtFlops(sc.flops)}</td></tr>
        <tr><td>Bytes</td><td class="mono">${fmtBytes(sc.bytes)}</td></tr>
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
    <div class="panel-header" style="margin-bottom:4px">
      <h3 class="panel-title">${escHtml(nd.label)}</h3>
      ${phaseBadgeHtml(nd.phase)}
    </div>
    <div class="mono" style="font-size:11px;color:var(--mat-sys-on-surface-variant);margin-bottom:8px;word-break:break-all">${escHtml(nd.scope_id)}</div>
    <table class="kv-table">
      <tr><td>Op</td><td class="mono">${escHtml(nd.op)} (n${nd.id})</td></tr>
      <tr><td>Precision</td><td>${precisionBadgeHtml(nd.precision)}</td></tr>
      <tr><td>Kernel</td><td class="mono" style="font-size:11px">${escHtml(nd.kernel)}</td></tr>
      <tr><td>Time</td><td class="mono">${fmtMs(nd.time_ms)} (${nd.pct_time.toFixed(2)}%)</td></tr>
      <tr><td>Perf / BW</td><td class="mono">${nd.tflops.toFixed(1)} TF / ${nd.gbps.toFixed(0)} GB/s</td></tr>
      <tr><td>Regs / SMEM</td><td class="mono">${nd.regs}r / ${nd.smem_kb} KB</td></tr>
      <tr><td>Spills</td><td>${spillBadgeHtml(nd.spills)}</td></tr>
      <tr><td>Stream</td><td class="mono">${escHtml(nd.stream)}</td></tr>
      ${attrRows}
    </table>
    <div style="margin-top:8px">
      ${
        (nd.fusions || []).length
          ? `<div style="margin-bottom:8px">
               <div class="inspector-stat-label">Compiler Fusions (${nd.fusions.length})</div>
               ${nd.fusions
                 .map(
                   (f) =>
                     `<div class="tensor-line" style="display:flex;gap:6px;align-items:baseline"><span class="tag-plain" style="font-size:10px;white-space:nowrap">${escHtml(f.tag)}</span><span style="font-size:11px;color:var(--mat-sys-on-surface-variant)">${escHtml(f.detail)}</span></div>`
                 )
                 .join('')}
             </div>`
          : ''
      }
      <div class="inspector-stat-label">Inputs (${(nd.inputs || []).length})</div>
      ${(nd.inputs || [])
        .map((iv) => `<div class="tensor-line">${escHtml(iv.name)}: ${escHtml(iv.dtype)}[${(iv.shape || []).join(',')}]${iv.is_param ? ' (param)' : ''}</div>`)
        .join('')}
    </div>
    <div style="margin-top:6px">
      <div class="inspector-stat-label">Outputs (${(nd.outputs || []).length})</div>
      ${(nd.outputs || [])
        .map((ov) => `<div class="tensor-line">${escHtml(ov.name)}: ${escHtml(ov.dtype)}[${(ov.shape || []).join(',')}]${ov.elided ? ' (elided \u2192 qcache)' : ov.arena_offset != null ? ` @${fmtBytes(ov.arena_offset)}` : ''}</div>`)
        .join('')}
    </div>`;
}
