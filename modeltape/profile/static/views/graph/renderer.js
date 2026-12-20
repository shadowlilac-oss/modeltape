/* SVG graph & minimap renderer with outer-highway edge routing */

import { escHtml, fmtMs, precLabel } from '../format.js';
import { boxStyle } from './styles.js';

function buildEdgesAndPills(lay, tc, edgeColor, bwdEdgeColor, auxEdgeColor) {
  const topBoxes = lay.boxes.filter((b) => b.depth === 0);
  const minLeftX = Math.min(...topBoxes.map((b) => b.x), 28);
  const maxRightX = Math.max(...topBoxes.map((b) => b.x + b.w), lay.width - 28);

  let edgesSvg = '';
  let pillsSvg = '';
  let rightLaneIdx = 0;
  let leftLaneIdx = 0;

  lay.edges.forEach((e) => {
    const a = lay.boxById.get(e.src);
    const b = lay.boxById.get(e.dst);
    if (!a || !b) return;

    const verticalGap = b.y - (a.y + a.h);
    const isAuxInput =
      a.type === 'input' && (a.data.name === 'pos' || a.data.name === 'targets' || a.data.name === 'cu_seqlens');
    const isLongSpan = verticalGap > 72 || verticalGap < -10 || isAuxInput;
    const strokeW = Math.max(1.2, Math.min(3.0, 0.85 + Math.log10(Math.max(100, e.nbytes)) * 0.28));

    let dPath = '';
    let pillX = null;
    let pillY = null;
    const isQcache = e.edge_kind === 'qcache';
    const isInplace = e.edge_kind === 'inplace';
    const qcacheColor = tc.dark ? '#4db6ac' : '#00897b';
    const inplaceColor = tc.dark ? '#81c995' : '#137333';
    const col = isQcache
      ? qcacheColor
      : isInplace
      ? inplaceColor
      : e.is_backward
      ? bwdEdgeColor
      : isAuxInput
      ? auxEdgeColor
      : edgeColor;
    const opacity = isQcache || isInplace ? 0.92 : e.is_backward ? 0.72 : isAuxInput ? 0.55 : 0.82;

    if (e.is_backward && verticalGap < 0) {
      const laneX = minLeftX - 24 - (leftLaneIdx % 6) * 14;
      leftLaneIdx++;
      const y1 = a.y + a.h * 0.5;
      const y2 = b.y + b.h * 0.5;
      dPath = `M ${a.x} ${y1} C ${laneX} ${y1}, ${laneX} ${y2}, ${b.x} ${y2}`;
    } else if (isLongSpan && a.depth === 0 && b.depth === 0) {
      const laneX = maxRightX + 26 + (rightLaneIdx % 6) * 14;
      rightLaneIdx++;
      const x1 = a.type === 'input' ? a.x + a.w / 2 : a.x + a.w;
      const y1 = a.type === 'input' ? a.y + a.h : a.y + a.h * 0.5;
      const x2 = b.x + b.w;
      const y2 = b.y + b.h * 0.5;
      dPath = `M ${x1} ${y1} C ${laneX} ${y1 + 20}, ${laneX} ${y2 - 12}, ${x2} ${y2}`;
      if (!isAuxInput && Math.abs(y2 - y1) > 90) {
        pillX = laneX - 6;
        pillY = (y1 + y2) / 2;
      }
    } else if (isLongSpan) {
      const sideX = Math.max(a.x + a.w, b.x + b.w) + 18;
      const y1 = a.y + a.h * 0.5;
      const y2 = b.y + b.h * 0.5;
      dPath = `M ${a.x + a.w} ${y1} C ${sideX} ${y1}, ${sideX} ${y2}, ${b.x + b.w} ${y2}`;
    } else {
      const x1 = a.x + a.w / 2;
      const y1 = a.y + a.h;
      const x2 = b.x + b.w / 2;
      const y2 = b.y;
      const dy = Math.max(18, Math.abs(y2 - y1) * 0.45);
      dPath = `M ${x1} ${y1} C ${x1} ${y1 + dy}, ${x2} ${y2 - dy}, ${x2} ${y2}`;
      if (verticalGap >= 26) {
        pillX = (x1 + x2) / 2;
        pillY = (y1 + y2) / 2;
      }
    }

    const marker = isQcache
      ? 'arrow-qcache'
      : isInplace
      ? 'arrow-inplace'
      : e.is_backward
      ? 'arrow-bwd'
      : isAuxInput
      ? 'arrow-aux'
      : 'arrow-fwd';
    const dashAttr = isQcache
      ? 'stroke-dasharray="4,3"'
      : isInplace
      ? 'stroke-dasharray="2,3"'
      : e.is_backward
      ? 'stroke-dasharray="5,3"'
      : '';
    edgesSvg += `<path d="${dPath}" fill="none" stroke="${col}" stroke-width="${strokeW.toFixed(1)}" stroke-opacity="${opacity}" marker-end="url(#${marker})" ${dashAttr}/>`;

    if (e.label && pillX !== null && pillY !== null) {
      const txt = e.count > 1 ? `${e.label} ×${e.count}` : e.label;
      const pw = txt.length * 5.8 + 10;
      pillsSvg += `
        <g class="edge-pill" pointer-events="none">
          <rect x="${pillX - pw / 2}" y="${pillY - 7.5}" width="${pw}" height="15" rx="4" fill="${tc.surface}" stroke="${tc.outline}" stroke-width="0.7" opacity="0.95"/>
          <text x="${pillX}" y="${pillY + 3}" text-anchor="middle" font-size="9.5" font-family="var(--font-mono)" fill="${tc.textMuted}">${escHtml(txt)}</text>
        </g>`;
    }
  });

  return { edgesSvg, pillsSvg };
}

function buildNodesSvg(lay, state, maxMs, tc) {
  const q = state.search.trim().toLowerCase();
  let nodesSvg = '';

  lay.boxes.forEach((box) => {
    const st = boxStyle(box, maxMs, tc, state.colorBy, state.includeBwd);
    const isMatch = q && `${box.label} ${box.sub || ''} ${box.scopeId || ''}`.toLowerCase().includes(q);
    const isSel =
      state.selected &&
      ((state.selected.type === 'scope' && box.scopeId === state.selected.item.id) ||
        (state.selected.type === 'op' && box.id === state.selected.item.uid) ||
        ((state.selected.type === 'input' || state.selected.type === 'output') && box.id === state.selected.item.id));

    const strokeCol = isMatch ? '#d93025' : isSel ? tc.primary : st.stroke;
    const strokeW = isMatch || isSel ? 2.6 : 1.4;

    if (box.type === 'scope_expanded') {
      nodesSvg += `
        <g class="gv-node" data-box-id="${escHtml(box.id)}" data-scope-id="${escHtml(box.scopeId)}" data-kind="scope_expanded">
          <rect x="${box.x}" y="${box.y}" width="${box.w}" height="${box.h}" rx="12" fill="${st.fill}" stroke="${strokeCol}" stroke-width="${strokeW}"/>
          <path d="M ${box.x} ${box.y + 12} Q ${box.x} ${box.y} ${box.x + 12} ${box.y} L ${box.x + box.w - 12} ${box.y} Q ${box.x + box.w} ${box.y} ${box.x + box.w} ${box.y + 12} L ${box.x + box.w} ${box.y + box.headerH} L ${box.x} ${box.y + box.headerH} Z"
                fill="${st.header}" stroke="none"/>
          <line x1="${box.x}" y1="${box.y + box.headerH}" x2="${box.x + box.w}" y2="${box.y + box.headerH}" stroke="${st.stroke}" stroke-opacity="0.35"/>
          <g class="gv-toggle" data-toggle-scope="${escHtml(box.scopeId)}" style="cursor:pointer">
            <rect x="${box.x + 8}" y="${box.y + 8}" width="18" height="18" rx="4" fill="${tc.surface}" stroke="${st.stroke}" stroke-width="1"/>
            <text x="${box.x + 17}" y="${box.y + 21}" text-anchor="middle" font-size="13" font-weight="700" fill="${tc.text}">&minus;</text>
          </g>
          <text x="${box.x + 34}" y="${box.y + 21}" font-size="12.5" font-weight="700" fill="${tc.text}" font-family="var(--font-brand)" style="cursor:pointer">${escHtml(box.label)}</text>
          <text x="${box.x + box.w - 10}" y="${box.y + 21}" text-anchor="end" font-size="10.5" fill="${tc.textMuted}" font-family="var(--font-mono)">${escHtml(box.sub)}</text>
        </g>`;
    } else if (box.type === 'scope_collapsed') {
      const badgeText = box.data.has_recompute ? '@rc' : precLabel(box.data.precision);
      const badgeW = Math.max(40, badgeText.length * 6.4 + 12);
      nodesSvg += `
        <g class="gv-node" data-box-id="${escHtml(box.id)}" data-scope-id="${escHtml(box.scopeId)}" data-kind="scope_collapsed" style="cursor:pointer">
          <rect x="${box.x + 3}" y="${box.y + 3}" width="${box.w}" height="${box.h}" rx="10" fill="${st.header}" stroke="${st.stroke}" stroke-width="0.9" opacity="0.55"/>
          <rect x="${box.x}" y="${box.y}" width="${box.w}" height="${box.h}" rx="10" fill="${st.fill}" stroke="${strokeCol}" stroke-width="${strokeW}"/>
          <g class="gv-toggle" data-toggle-scope="${escHtml(box.scopeId)}">
            <rect x="${box.x + 10}" y="${box.y + 11}" width="18" height="18" rx="4" fill="${tc.surface}" stroke="${st.stroke}" stroke-width="1"/>
            <text x="${box.x + 19}" y="${box.y + 24}" text-anchor="middle" font-size="13" font-weight="700" fill="${tc.text}">+</text>
          </g>
          <text x="${box.x + 35}" y="${box.y + 24}" font-size="12.5" font-weight="700" fill="${tc.text}" font-family="var(--font-brand)">${escHtml(box.label)}</text>
          <text x="${box.x + 35}" y="${box.y + 42}" font-size="10.5" fill="${tc.textMuted}" font-family="var(--font-mono)">${escHtml(box.sub)}</text>
          <rect x="${box.x + box.w - badgeW - 8}" y="${box.y + 10}" width="${badgeW}" height="17" rx="5" fill="${st.header}"/>
          <text x="${box.x + box.w - badgeW / 2 - 8}" y="${box.y + 22}" text-anchor="middle" font-size="9.5" font-weight="700" fill="${tc.text}" font-family="var(--font-mono)">${escHtml(badgeText)}</text>
        </g>`;
    } else if (box.type === 'op') {
      const ftags = (box.data.fusions || []).map((f) => f.tag);
      const pillTag = ftags.length > 1 ? `${ftags[0]} +${ftags.length - 1}` : ftags[0] || '';
      const pillW = pillTag ? Math.min(118, pillTag.length * 5.8 + 10) : 0;
      const maxLblChars = Math.max(12, Math.floor((box.w - pillW - 20) / 6.6));
      const lbl = box.label.length > maxLblChars ? box.label.slice(0, maxLblChars - 1) + '…' : box.label;
      const pillCol =
        box.data.fusions?.[0]?.kind === 'horiz'
          ? '#e37400'
          : box.data.fusions?.[0]?.kind === 'qcache' || box.data.fusions?.[0]?.kind === 'elided'
          ? '#00897b'
          : box.data.fusions?.[0]?.kind === 'inplace'
          ? '#137333'
          : '#8430ce';
      const pillSvg = pillTag
        ? `<rect x="${box.x + box.w - pillW - 6}" y="${box.y + 6}" width="${pillW}" height="15" rx="4" fill="${pillCol}" fill-opacity="${tc.dark ? 0.28 : 0.14}" stroke="${pillCol}" stroke-width="0.7"/>
           <text x="${box.x + box.w - pillW / 2 - 6}" y="${box.y + 16.5}" text-anchor="middle" font-size="8.8" font-weight="700" fill="${tc.dark ? '#e6e1e5' : pillCol}" font-family="var(--font-mono)">${escHtml(pillTag)}</text>`
        : '';
      nodesSvg += `
        <g class="gv-node" data-box-id="${escHtml(box.id)}" data-kind="op" style="cursor:pointer">
          <rect x="${box.x}" y="${box.y}" width="${box.w}" height="${box.h}" rx="8" fill="${st.fill}" stroke="${strokeCol}" stroke-width="${strokeW}"/>
          <text x="${box.x + 10}" y="${box.y + 19}" font-size="11.5" font-weight="700" fill="${tc.text}" font-family="var(--font-plain)">${escHtml(lbl)}</text>
          ${pillSvg}
          <text x="${box.x + 10}" y="${box.y + box.h - 11}" font-size="10" fill="${tc.textMuted}" font-family="var(--font-mono)">${escHtml(box.sub)}</text>
          <text x="${box.x + box.w - 8}" y="${box.y + box.h - 11}" text-anchor="end" font-size="10" font-weight="600" fill="${tc.primary}" font-family="var(--font-mono)">${fmtMs(box.data.time_ms)}</text>
        </g>`;
    } else {
      nodesSvg += `
        <g class="gv-node" data-box-id="${escHtml(box.id)}" data-kind="${box.type}" style="cursor:pointer">
          <rect x="${box.x}" y="${box.y}" width="${box.w}" height="${box.h}" rx="20" fill="${st.fill}" stroke="${strokeCol}" stroke-width="${strokeW}"/>
          <text x="${box.x + box.w / 2}" y="${box.y + 18}" text-anchor="middle" font-size="11.5" font-weight="700" fill="${tc.text}">${escHtml(box.label)}</text>
          <text x="${box.x + box.w / 2}" y="${box.y + 33}" text-anchor="middle" font-size="10" fill="${tc.textMuted}" font-family="var(--font-mono)">${escHtml(box.sub)}</text>
        </g>`;
    }
  });
  return nodesSvg;
}

export function renderGraphSvg(svg, lay, state, maxMs, tc) {
  const edgeColor = tc.dark ? '#8a94a6' : '#5f6368';
  const bwdEdgeColor = tc.dark ? '#c58af9' : '#8430ce';
  const auxEdgeColor = tc.dark ? '#6ea8fe' : '#4a80d6';

  const { edgesSvg, pillsSvg } = buildEdgesAndPills(lay, tc, edgeColor, bwdEdgeColor, auxEdgeColor);
  const nodesSvg = buildNodesSvg(lay, state, maxMs, tc);

  svg.innerHTML = `
    <defs>
      <marker id="arrow-fwd" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${edgeColor}"/>
      </marker>
      <marker id="arrow-aux" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${auxEdgeColor}"/>
      </marker>
      <marker id="arrow-bwd" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${bwdEdgeColor}"/>
      </marker>
      <marker id="arrow-qcache" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${tc.dark ? '#4db6ac' : '#00897b'}"/>
      </marker>
      <marker id="arrow-inplace" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${tc.dark ? '#81c995' : '#137333'}"/>
      </marker>
    </defs>
    <g id="gv-viewport">
      ${nodesSvg}
      ${edgesSvg}
      ${pillsSvg}
    </g>`;
}

export function renderMinimapSvg(minimapEl, stageEl, state, tc) {
  if (!state.layout) return;
  const lay = state.layout;
  const mw = 168;
  const mh = 112;
  const s = Math.min((mw - 10) / Math.max(1, lay.width), (mh - 10) / Math.max(1, lay.height));
  const ox = (mw - lay.width * s) / 2;
  const oy = (mh - lay.height * s) / 2;

  const sw = stageEl.clientWidth || 800;
  const sh = stageEl.clientHeight || 500;
  const vx = (-state.panX / state.scale) * s + ox;
  const vy = (-state.panY / state.scale) * s + oy;
  const vw = (sw / state.scale) * s;
  const vh = (sh / state.scale) * s;

  const rects = lay.boxes
    .map(
      (b) =>
        `<rect x="${(ox + b.x * s).toFixed(1)}" y="${(oy + b.y * s).toFixed(1)}" width="${Math.max(2, b.w * s).toFixed(1)}" height="${Math.max(2, b.h * s).toFixed(1)}" fill="${b.type === 'scope_expanded' ? 'none' : tc.primary}" fill-opacity="0.45" stroke="${tc.primary}" stroke-width="0.6"/>`
    )
    .join('');

  minimapEl.innerHTML = `
    <svg width="${mw}" height="${mh}" viewBox="0 0 ${mw} ${mh}">
      ${rects}
      <rect x="${vx.toFixed(1)}" y="${vy.toFixed(1)}" width="${Math.max(8, vw).toFixed(1)}" height="${Math.max(8, vh).toFixed(1)}"
            fill="${tc.primary}" fill-opacity="0.14" stroke="${tc.primary}" stroke-width="1.3"/>
    </svg>`;
}
