/* Color palettes, heat-map gradient & legend helpers for Model Graph Explorer */

import { fmtMs, precLabel } from '../format.js';

export const STRUCTURE_PALETTE = {
  light: {
    input: { fill: '#e8f0fe', stroke: '#1a73e8', header: '#d2e3fc' },
    output: { fill: '#fce8e6', stroke: '#d93025', header: '#fad2cf' },
    embed: { fill: '#e4f7fb', stroke: '#007b83', header: '#cbf0f8' },
    stage: { fill: '#f1f3f4', stroke: '#5f6368', header: '#e8eaed' },
    layer: { fill: '#f8fafd', stroke: '#5f7399', header: '#e9eef6' },
    loop: { fill: '#f3e8fd', stroke: '#8430ce', header: '#e9d2fd' },
    loop_iter: { fill: '#faf5ff', stroke: '#a142f4', header: '#f3e8fd' },
    attn: { fill: '#e8f0fe', stroke: '#1967d2', header: '#d2e3fc' },
    gdn: { fill: '#e0f2f1', stroke: '#00796b', header: '#b2dfdb' },
    ffn: { fill: '#e6f4ea', stroke: '#137333', header: '#ceead6' },
    moe: { fill: '#f3e8fd', stroke: '#7627bb', header: '#e9d2fd' },
    head: { fill: '#fef7e0', stroke: '#b06000', header: '#feefc3' },
    block: { fill: '#f8fafd', stroke: '#747775', header: '#e9eef6' },
    op: { fill: '#ffffff', stroke: '#9aa0a6', header: '#f1f3f4' },
    op_recomp: { fill: '#fff8e1', stroke: '#f29900', header: '#ffecb3' },
    op_bwd: { fill: '#faf5ff', stroke: '#9334e6', header: '#f3e8fd' },
  },
  dark: {
    input: { fill: '#152942', stroke: '#8ab4f8', header: '#1b385c' },
    output: { fill: '#3d1917', stroke: '#f28b82', header: '#57221e' },
    embed: { fill: '#103238', stroke: '#4dd0e1', header: '#16454d' },
    stage: { fill: '#23262d', stroke: '#9aa0a6', header: '#2e323b' },
    layer: { fill: '#1d222c', stroke: '#7c93b8', header: '#262d3a' },
    loop: { fill: '#2c1b3e', stroke: '#c58af9', header: '#3d2457' },
    loop_iter: { fill: '#251933', stroke: '#af5cf7', header: '#35224a' },
    attn: { fill: '#172740', stroke: '#8ab4f8', header: '#1e3557' },
    gdn: { fill: '#122f2d', stroke: '#4db6ac', header: '#19423f' },
    ffn: { fill: '#152e1d', stroke: '#81c995', header: '#1d4028' },
    moe: { fill: '#2c1b3e', stroke: '#d7aefb', header: '#3d2457' },
    head: { fill: '#362712', stroke: '#fdd663', header: '#4d3719' },
    block: { fill: '#1f2228', stroke: '#8e918f', header: '#2a2e36' },
    op: { fill: '#22252c', stroke: '#6c727f', header: '#2d313a' },
    op_recomp: { fill: '#362811', stroke: '#ffb866', header: '#4d3816' },
    op_bwd: { fill: '#2a1d38', stroke: '#c58af9', header: '#3a274d' },
  },
};

export const PREC_COLORS = {
  nvfp4: '#e37400',
  nvfp4_sparse: '#9334e6',
  mxfp8: '#00897b',
  mxfp8_sparse: '#00acc1',
  bf16: '#1a73e8',
  f32: '#5f6368',
  'zero-copy': '#80868b',
};

export const STREAM_COLORS = {
  COMPUTE: '#1a73e8',
  COMM: '#c2185b',
  IO: '#00897b',
};

export function heatColor(ratio, dark) {
  const t = Math.max(0, Math.min(1, ratio));
  if (dark) {
    const r = Math.round(35 + t * 185);
    const g = Math.round(42 + (t < 0.5 ? t * 140 : (1 - t) * 140));
    const b = Math.round(52 - t * 28);
    return {
      fill: `rgb(${r},${g},${b})`,
      stroke: t > 0.5 ? '#ff8a80' : '#ffb866',
      header: `rgb(${Math.min(255, r + 18)},${Math.max(20, g - 8)},${Math.max(20, b - 8)})`,
    };
  }
  const r = Math.round(248 + t * 5);
  const g = Math.round(246 - t * 155);
  const b = Math.round(242 - t * 170);
  return {
    fill: `rgb(${r},${g},${b})`,
    stroke: t > 0.55 ? '#c5221f' : '#e37400',
    header: `rgb(${r},${Math.max(60, g - 16)},${Math.max(60, b - 18)})`,
  };
}

export function boxStyle(box, maxMs, tc, colorBy, includeBwd) {
  const pal = tc.dark ? STRUCTURE_PALETTE.dark : STRUCTURE_PALETTE.light;
  if (box.type === 'input') return pal.input;
  if (box.type === 'output') return pal.output;

  const d = box.data;
  if (colorBy === 'heat') {
    const ms = box.type === 'op' ? d.time_ms : includeBwd ? d.time_ms : d.fwd_time_ms;
    return heatColor(Math.sqrt((ms || 0) / Math.max(1e-6, maxMs)), tc.dark);
  }
  if (colorBy === 'precision') {
    const col = PREC_COLORS[d.precision] || '#1a73e8';
    return {
      fill: tc.dark ? '#1f232b' : '#ffffff',
      stroke: col,
      header: tc.dark ? `${col}33` : `${col}22`,
    };
  }
  if (colorBy === 'fusions') {
    const f = box.type === 'op' ? d.fusions?.[0] : null;
    if (box.type === 'op' && f) {
      const col =
        f.kind === 'horiz'
          ? '#e37400'
          : f.kind === 'qcache' || f.kind === 'elided'
          ? '#00897b'
          : f.kind === 'inplace'
          ? '#137333'
          : '#8430ce';
      return {
        fill: tc.dark ? `${col}22` : `${col}14`,
        stroke: col,
        header: tc.dark ? `${col}38` : `${col}26`,
      };
    }
    if (box.type !== 'op' && (d.fused_count || 0) > 0) {
      return {
        fill: tc.dark ? '#172c2a' : '#e6f5f3',
        stroke: '#00897b',
        header: tc.dark ? '#1d3c38' : '#cdeae6',
      };
    }
    return {
      fill: tc.dark ? '#1f2228' : '#f8f9fa',
      stroke: tc.dark ? '#4c525e' : '#bdc1c6',
      header: tc.dark ? '#282c34' : '#eef0f2',
    };
  }
  if (colorBy === 'stream') {
    const col = STREAM_COLORS[d.stream || 'COMPUTE'] || '#1a73e8';
    return {
      fill: tc.dark ? '#1f232b' : '#ffffff',
      stroke: col,
      header: tc.dark ? `${col}33` : `${col}22`,
    };
  }
  if (box.type === 'op') {
    if (d.is_recompute) return pal.op_recomp;
    if (d.is_backward) return pal.op_bwd;
    return pal.op;
  }
  return pal[d.kind] || pal.block;
}

export function renderLegendHtml(colorBy, maxMs) {
  if (colorBy === 'heat') {
    return `<span>Kernel Time Heat:</span><span style="width:84px;height:10px;border-radius:4px;background:linear-gradient(90deg,#f8f6f2,#f29900,#c5221f)"></span><span class="mono">0 &rarr; ${fmtMs(maxMs)}</span>`;
  }
  if (colorBy === 'precision') {
    return ['nvfp4', 'nvfp4_sparse', 'mxfp8', 'bf16']
      .map((p) => `<span class="legend-item"><span class="legend-dot" style="background:${PREC_COLORS[p]}"></span>${precLabel(p)}</span>`)
      .join('');
  }
  if (colorBy === 'fusions') {
    return `
      <span class="legend-item"><span class="legend-dot" style="background:#e37400"></span>Horiz GEMM</span>
      <span class="legend-item"><span class="legend-dot" style="background:#00897b"></span>Quant Cache / Elided</span>
      <span class="legend-item"><span class="legend-dot" style="background:#137333"></span>In-Place Accum</span>
      <span class="legend-item"><span class="legend-dot" style="background:#8430ce"></span>Fused Op</span>`;
  }
  if (colorBy === 'stream') {
    return Object.entries(STREAM_COLORS)
      .map(([k, c]) => `<span class="legend-item"><span class="legend-dot" style="background:${c}"></span>${k}</span>`)
      .join('');
  }
  return `
    <span class="legend-item"><span class="legend-dot" style="background:#1967d2"></span>Attn</span>
    <span class="legend-item"><span class="legend-dot" style="background:#00796b"></span>GDN / qcache edge</span>
    <span class="legend-item"><span class="legend-dot" style="background:#137333"></span>FFN / in-place</span>
    <span class="legend-item"><span class="legend-dot" style="background:#8430ce"></span>MoE / Loop</span>
    <span class="legend-item"><span class="legend-dot" style="background:#f29900"></span>@recompute</span>`;
}
