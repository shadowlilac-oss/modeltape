/* Trace Viewer layout: swimlane grouping, row construction, span coloring, and axis ticks */

import { CATEGORY_COLORS, fmtMs } from '../format.js';

export const GUTTER_W = 152;
export const RULER_H = 26;

export const STREAM_LANES = [
  { id: 'StreamId.COMPUTE', title: 'COMPUTE', sub: 'GPU', color: '#1a73e8' },
  { id: 'StreamId.COMM', title: 'COMM', sub: 'GPU', color: '#c2185b' },
  { id: 'StreamId.IO', title: 'IO', sub: 'GPU', color: '#00897b' },
  { id: 'Optimizer', title: 'Optimizer', sub: 'GPU', color: '#f57c00' },
  { id: 'DataLoader', title: 'DataLoader', sub: 'Host', color: '#00796b' },
];

export const CATEGORY_ORDER = [
  'GEMM',
  'Attention',
  'Linear Attn',
  'MoE',
  'Loss / CE',
  'Norm / RoPE',
  'Elementwise',
  'Memory / Embed',
  'Grad Accum',
  'Collective',
  'Optimizer',
  'DataLoader',
];

function blockSortKey(blk) {
  if (blk === 'embed') return [0, 0, blk];
  if (blk === 'engram' || blk === 'ple') return [1, 0, blk];
  const m = /^([a-zA-Z_]+)\.(\d+)$/.exec(blk);
  if (m) {
    const grp = m[1] === 'prelude' ? 2 : m[1] === 'layers' || m[1] === 'core' ? 3 : 4;
    return [grp, Number(m[2]), blk];
  }
  if (blk === 'head' || blk === 'mtp') return [5, 0, blk];
  if (blk === 'Optimizer') return [6, 0, blk];
  if (blk === 'DataLoader') return [7, 0, blk];
  return [4, 9999, blk];
}

export function spanGroupKey(sp, groupBy) {
  if (groupBy === 'stream') return sp.lane || 'StreamId.COMPUTE';
  if (groupBy === 'block') {
    if (sp.block) return sp.block;
    if (sp.lane === 'Optimizer') return 'Optimizer';
    if (sp.lane === 'DataLoader') return 'DataLoader';
    const parts = String(sp.scope || '').split('/');
    return parts[1] || 'model';
  }
  // Default: category
  if (sp.lane === 'Optimizer') return 'Optimizer';
  if (sp.lane === 'DataLoader') return 'DataLoader';
  if (sp.lane === 'StreamId.COMM') return 'Collective';
  return sp.category || 'Elementwise';
}

export function buildTraceRows(spans, groupBy) {
  const stats = new Map();
  spans.forEach((sp) => {
    const k = spanGroupKey(sp, groupBy);
    let cur = stats.get(k);
    if (!cur) {
      cur = { id: k, count: 0, totalMs: 0 };
      stats.set(k, cur);
    }
    cur.count += 1;
    cur.totalMs += Number(sp.dur_ms || 0);
  });

  if (groupBy === 'stream') {
    return STREAM_LANES.map((l) => {
      const st = stats.get(l.id) || { count: 0, totalMs: 0 };
      return { ...l, count: st.count, totalMs: st.totalMs };
    });
  }

  if (groupBy === 'block') {
    const keys = [...stats.keys()].sort((a, b) => {
      const ka = blockSortKey(a);
      const kb = blockSortKey(b);
      if (ka[0] !== kb[0]) return ka[0] - kb[0];
      if (ka[1] !== kb[1]) return ka[1] - kb[1];
      return ka[2].localeCompare(kb[2]);
    });
    return keys.map((k) => {
      const st = stats.get(k);
      const col =
        k === 'Optimizer' ? '#f57c00' : k === 'DataLoader' ? '#00796b' : k === 'head' ? '#d93025' : '#1a73e8';
      return {
        id: k,
        title: k,
        sub: `${st.count} · ${fmtMs(st.totalMs)}`,
        color: col,
        count: st.count,
        totalMs: st.totalMs,
      };
    });
  }

  // Category mode (default): canonical order for present categories, followed by any extras
  const seen = new Set();
  const ordered = [];
  CATEGORY_ORDER.forEach((cat) => {
    if (stats.has(cat)) {
      ordered.push(cat);
      seen.add(cat);
    }
  });
  [...stats.keys()].sort().forEach((k) => {
    if (!seen.has(k)) ordered.push(k);
  });
  if (!ordered.length) ordered.push('GEMM');
  return ordered.map((cat) => {
    const st = stats.get(cat) || { count: 0, totalMs: 0 };
    return {
      id: cat,
      title: cat,
      sub: `${st.count} · ${fmtMs(st.totalMs)}`,
      color: CATEGORY_COLORS[cat] || '#1a73e8',
      count: st.count,
      totalMs: st.totalMs,
    };
  });
}

export function spanColor(sp) {
  if (sp.phase === 'recompute') return '#f29900';
  if (sp.lane === 'StreamId.COMM') return '#c2185b';
  if (sp.lane === 'StreamId.IO') return '#00897b';
  if (sp.lane === 'Optimizer') return '#f57c00';
  if (sp.lane === 'DataLoader') return '#00796b';
  return CATEGORY_COLORS[sp.category] || '#1a73e8';
}

export function computeTicks(plotW, viewStart, viewEnd) {
  const viewDur = Math.max(1e-4, viewEnd - viewStart);
  const targetTicks = Math.max(4, Math.floor(plotW / 110));
  const rawStep = viewDur / targetTicks;
  const mag = 10 ** Math.floor(Math.log10(rawStep));
  const norm = rawStep / mag;
  const niceStep = (norm < 1.5 ? 1 : norm < 3.5 ? 2 : norm < 7.5 ? 5 : 10) * mag;
  const firstTick = Math.ceil(viewStart / niceStep) * niceStep;
  const ticks = [];
  for (let t = firstTick; t <= viewEnd; t += niceStep) ticks.push(t);
  return ticks;
}
