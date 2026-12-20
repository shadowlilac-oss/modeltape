/* Trace Viewer bottom span detail inspector panel */

import {
  escHtml,
  fmtBytes,
  fmtFlops,
  fmtMs,
  phaseBadgeHtml,
  precisionBadgeHtml,
  spillBadgeHtml,
} from '../format.js';

export function renderTraceInspector(inspectorEl, sp) {
  if (!sp) {
    inspectorEl.innerHTML = `<div class="panel-meta">No span selected</div>`;
    return;
  }
  const fusionTags = (sp.fusions || [])
    .map((t) => `<span class="tag-plain" style="font-size:10px">${escHtml(t)}</span>`)
    .join(' ');
  inspectorEl.innerHTML = `
    <div class="panel-header" style="margin-bottom:6px">
      <div style="display:flex;align-items:center;gap:8px;min-width:0;flex-wrap:wrap">
        <strong style="font-size:12.5px">${escHtml(sp.name)}</strong>
        ${phaseBadgeHtml(sp.phase)}
        ${precisionBadgeHtml(sp.precision)}
        ${spillBadgeHtml(sp.spills)}
        ${fusionTags}
      </div>
      <span class="mono" style="font-size:11px;color:var(--mat-sys-on-surface-variant)">${escHtml(sp.scope)}</span>
    </div>
    <div class="inspector-grid">
      <div><div class="inspector-stat-label">Category / Lane</div><div class="inspector-stat-val">${escHtml(sp.category || '-')} · ${escHtml(sp.lane)}</div></div>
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
