/* Trace Viewer HiDPI canvas renderers: ruler, overview minimap, and main swimlane timeline */

import { fmtMs, getThemeColors, setupHiDpiCanvas } from '../format.js';
import { GUTTER_W, RULER_H, buildTraceRows, computeTicks, spanColor, spanGroupKey } from './layout.js';

export function drawRuler(rulerCanvas, W, xOf, ticks, tc, groupBy, rowCount) {
  const ctx = setupHiDpiCanvas(rulerCanvas, W, RULER_H);
  ctx.fillStyle = tc.surfaceLow;
  ctx.fillRect(0, 0, W, RULER_H);
  ctx.fillStyle = tc.textMuted;
  ctx.font = '600 10.5px var(--font-plain)';
  const hdr = groupBy === 'category' ? 'Category' : groupBy === 'block' ? 'Block' : 'Stream';
  ctx.fillText(`${hdr} (${rowCount})`, 10, 17);

  ctx.strokeStyle = tc.outline;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(GUTTER_W, 0);
  ctx.lineTo(GUTTER_W, RULER_H);
  ctx.moveTo(0, RULER_H - 0.5);
  ctx.lineTo(W, RULER_H - 0.5);
  ctx.stroke();

  ctx.font = '400 10px var(--font-mono)';
  ticks.forEach((t) => {
    const x = xOf(t);
    if (x < GUTTER_W || x > W - 44) return;
    ctx.strokeStyle = tc.axis;
    ctx.beginPath();
    ctx.moveTo(x, RULER_H - 6);
    ctx.lineTo(x, RULER_H);
    ctx.stroke();
    ctx.fillStyle = tc.axis;
    ctx.fillText(fmtMs(t), x + 4, RULER_H - 8);
  });
}

export function drawMinimap(mmWrap, mmCanvas, spans, rows, state, totalWall) {
  const tc = getThemeColors();
  const W = Math.max(300, mmWrap.clientWidth || 800);
  const H = 40;
  const ctx = setupHiDpiCanvas(mmCanvas, W, H);
  ctx.fillStyle = tc.bg;
  ctx.fillRect(0, 0, W, H);

  const plotW = W - GUTTER_W - 8;
  ctx.fillStyle = tc.surfaceLow;
  ctx.fillRect(0, 0, GUTTER_W, H);
  ctx.fillStyle = tc.textMuted;
  ctx.font = '500 10.5px var(--font-plain)';
  ctx.fillText('Timeline', 10, 23);

  const scale = plotW / Math.max(1e-6, totalWall * 1.02);
  const rowIdx = new Map(rows.map((r, i) => [r.id, i]));
  const rowH = (H - 6) / Math.max(1, rows.length);
  spans.forEach((sp) => {
    if (state.phaseFilter !== 'all' && sp.phase !== state.phaseFilter) return;
    const ri = rowIdx.get(spanGroupKey(sp, state.groupBy)) ?? 0;
    const x = GUTTER_W + sp.start_ms * scale;
    const w = Math.max(1.2, sp.dur_ms * scale);
    ctx.fillStyle = spanColor(sp);
    ctx.globalAlpha = 0.85;
    ctx.fillRect(x, 3 + ri * rowH, w, Math.max(2, rowH - 1));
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

export function drawTimelineCanvas(dom, spans, state, totalWall) {
  const tc = getThemeColors();
  const visibleSpans = spans.filter((sp) => state.phaseFilter === 'all' || sp.phase === state.phaseFilter);
  const rows = buildTraceRows(visibleSpans, state.groupBy);
  state.rows = rows;

  const W = Math.max(500, dom.mainWrap.clientWidth || 900);
  const minWrapH = Math.max(280, dom.mainWrap.clientHeight || 340);
  const rowH =
    state.groupBy === 'block'
      ? 32
      : Math.max(38, Math.floor(minWrapH / Math.max(1, Math.min(rows.length, 9))));
  const H = Math.max(minWrapH, rows.length * rowH);
  const ctx = setupHiDpiCanvas(dom.canvas, W, H);

  ctx.fillStyle = tc.bg;
  ctx.fillRect(0, 0, W, H);

  const plotW = Math.max(100, W - GUTTER_W - 10);
  const viewDur = Math.max(1e-4, state.viewEnd - state.viewStart);
  const xOf = (ms) => GUTTER_W + ((ms - state.viewStart) / viewDur) * plotW;
  const ticks = computeTicks(plotW, state.viewStart, state.viewEnd);

  drawRuler(dom.rulerCanvas, W, xOf, ticks, tc, state.groupBy, rows.length);

  ticks.forEach((t) => {
    const x = xOf(t);
    if (x < GUTTER_W || x > W - 44) return;
    ctx.strokeStyle = tc.grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, H);
    ctx.stroke();
  });

  rows.forEach((row, i) => {
    const y = i * rowH;
    if (i % 2 === 1) {
      ctx.fillStyle = tc.dark ? 'rgba(255,255,255,0.018)' : 'rgba(11,87,208,0.018)';
      ctx.fillRect(GUTTER_W, y, W - GUTTER_W, rowH);
    }
    ctx.strokeStyle = tc.grid;
    ctx.beginPath();
    ctx.moveTo(0, y + rowH);
    ctx.lineTo(W, y + rowH);
    ctx.stroke();

    ctx.fillStyle = tc.surface;
    ctx.fillRect(0, y, GUTTER_W, rowH - 1);
    ctx.fillStyle = row.color || tc.primary;
    ctx.fillRect(0, y + 4, 3.5, rowH - 9);

    ctx.fillStyle = tc.text;
    ctx.font = '600 11px var(--font-plain)';
    const titleTxt = row.title.length > 17 ? row.title.slice(0, 16) + '…' : row.title;
    ctx.fillText(titleTxt, 10, y + rowH * 0.44);
    ctx.fillStyle = tc.textMuted;
    ctx.font = '400 9.5px var(--font-mono)';
    ctx.fillText(row.sub, 10, y + rowH * 0.78);
  });

  ctx.strokeStyle = tc.outline;
  ctx.beginPath();
  ctx.moveTo(GUTTER_W, 0);
  ctx.lineTo(GUTTER_W, H);
  ctx.stroke();

  const q = state.search.trim().toLowerCase();
  const rowIdx = new Map(rows.map((r, i) => [r.id, i]));
  const hitBoxes = [];

  ctx.save();
  ctx.beginPath();
  ctx.rect(GUTTER_W, 0, plotW + 10, H);
  ctx.clip();

  visibleSpans.forEach((sp) => {
    const x1 = xOf(sp.start_ms);
    const x2 = xOf(sp.start_ms + sp.dur_ms);
    if (x2 < GUTTER_W || x1 > W) return;

    const ri = rowIdx.get(spanGroupKey(sp, state.groupBy)) ?? 0;
    const barPad = Math.max(4, Math.floor(rowH * 0.14));
    const by = ri * rowH + barPad;
    const bh = Math.max(14, rowH - barPad * 2);
    const bx = Math.max(GUTTER_W, x1);
    const bw = Math.max(2, Math.min(W, x2) - bx);

    const matchesSearch =
      !q || `${sp.name} ${sp.op} ${sp.scope} ${sp.kernel} ${sp.category}`.toLowerCase().includes(q);
    const isSel = state.selected && state.selected.id === sp.id;

    ctx.globalAlpha = matchesSearch ? 0.94 : 0.18;
    ctx.fillStyle = spanColor(sp);
    ctx.fillRect(bx, by, bw, bh);

    if (sp.phase === 'recompute' && bw > 6) {
      ctx.fillStyle = 'rgba(255,255,255,0.28)';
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
      ctx.font = '500 10px var(--font-plain)';
      const maxChars = Math.floor((bw - 8) / 6.3);
      const lbl = sp.name.length > maxChars ? sp.name.slice(0, Math.max(1, maxChars - 1)) + '…' : sp.name;
      ctx.fillText(lbl, bx + 4, by + bh * 0.67);
    }
    ctx.globalAlpha = 1;

    hitBoxes.push({ sp, x: bx, y: by, w: bw, h: bh });
  });

  ctx.restore();
  state.hitBoxes = hitBoxes;
  drawMinimap(dom.mmWrap, dom.mmCanvas, spans, rows, state, totalWall);
}
