/* Roofline: log-log operational intensity vs achieved TFLOPS on GB10 SM121A */

import {
  boundBadgeHtml,
  CATEGORY_COLORS,
  escHtml,
  fmtMs,
  getThemeColors,
  hideTooltip,
  phaseBadgeHtml,
  precisionBadgeHtml,
  showTooltip,
  spillBadgeHtml,
} from './format.js';

export function renderRoofline(container, data) {
  const allPoints = data.points || [];
  const ceilings = data.ceilings || [];
  const peakBw = Number(data.peak_bw_gbps || 273.0);

  const state = {
    phase: 'all',
    selected: allPoints[0] || null,
  };

  const ceilingSummary = ceilings.length
    ? ceilings.map((c) => `${c.key.replace('nvfp4_sparse', 'SP').toUpperCase()} ${c.tflops}`).join(' / ') + ' TF'
    : 'BF16 125 / MXFP8 250 / NVFP4 500 / SP 1000 TF';

  container.classList.remove('full-bleed');
  container.innerHTML = `
    <div class="view-bar">
      <div>
        <span class="view-title">Roofline</span>
        <span class="view-meta mono">${peakBw} GB/s &middot; ${escHtml(ceilingSummary)}</span>
      </div>
      <div class="seg-group" id="rf-phase-pills">
        <button class="seg-btn active" data-phase="all">All (${allPoints.length})</button>
        <button class="seg-btn" data-phase="fwd">Fwd</button>
        <button class="seg-btn" data-phase="bwd">Bwd</button>
        <button class="seg-btn" data-phase="recompute">@rc</button>
      </div>
    </div>

    <div class="split-with-inspector">
      <div class="col-stack">
        <section class="panel">
          <div id="roofline-svg-box" style="width:100%;height:410px;"></div>
          <div class="legend-grid" style="margin-top:6px" id="rf-legend"></div>
        </section>

        <section class="panel">
          <div class="panel-header"><h2 class="panel-title">Top Ops</h2></div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Op</th>
                  <th>Phase</th>
                  <th>Prec</th>
                  <th class="num">AI</th>
                  <th class="num">TF</th>
                  <th class="num">GB/s</th>
                  <th class="num">Roof %</th>
                  <th class="num">Time</th>
                  <th>Bound</th>
                </tr>
              </thead>
              <tbody id="rf-table-body"></tbody>
            </table>
          </div>
        </section>
      </div>

      <aside class="panel inspector-panel" id="rf-inspector"></aside>
    </div>
  `;

  const svgBox = container.querySelector('#roofline-svg-box');
  const legendBox = container.querySelector('#rf-legend');
  const tableBody = container.querySelector('#rf-table-body');
  const inspector = container.querySelector('#rf-inspector');

  function filteredPoints() {
    return allPoints.filter((p) => state.phase === 'all' || p.phase === state.phase);
  }

  function renderInspector() {
    const p = state.selected;
    if (!p) {
      inspector.innerHTML = `<div class="empty-state" style="min-height:140px">No op selected</div>`;
      return;
    }
    const bwCapTf = (p.ai * peakBw) / 1000;
    const roofCap = Math.min(p.peak_tflops || 125, bwCapTf);
    const headroom = Math.max(0, roofCap - p.tflops);
    inspector.innerHTML = `
      <div class="panel-header" style="margin-bottom:4px">
        <h3 class="panel-title" style="word-break:break-word">${escHtml(p.name)}</h3>
        ${phaseBadgeHtml(p.phase)}
      </div>
      <div class="mono" style="font-size:11px;color:var(--mat-sys-on-surface-variant);margin-bottom:8px;word-break:break-all">${escHtml(p.scope)}</div>
      <table class="kv-table">
        <tr><td>Precision</td><td>${precisionBadgeHtml(p.precision)}</td></tr>
        <tr><td>Bound</td><td>${boundBadgeHtml(p.boundness)}</td></tr>
        <tr><td>Achieved</td><td class="mono">${p.tflops.toFixed(2)} TFLOPS</td></tr>
        <tr><td>Ceiling</td><td class="mono">${roofCap.toFixed(2)} TFLOPS</td></tr>
        <tr><td>Roof Eff.</td><td class="mono">${p.roofline_eff_pct.toFixed(1)}%</td></tr>
        <tr><td>Headroom</td><td class="mono">+${headroom.toFixed(2)} TFLOPS</td></tr>
        <tr><td>AI</td><td class="mono">${p.ai.toFixed(2)} FLOP/B</td></tr>
        <tr><td>Bandwidth</td><td class="mono">${p.gbps.toFixed(1)} GB/s</td></tr>
        <tr><td>Time</td><td class="mono">${fmtMs(p.time_ms)} (${p.pct_time.toFixed(2)}%)</td></tr>
        <tr><td>Kernel</td><td class="mono" style="font-size:11px">${escHtml(p.kernel)}</td></tr>
        <tr><td>SASS</td><td class="mono">${escHtml(p.sass_class)}</td></tr>
        <tr><td>Regs / SMEM</td><td class="mono">${p.regs}r / ${p.smem_kb} KB</td></tr>
        <tr><td>Spills</td><td>${spillBadgeHtml(p.spills)}</td></tr>
      </table>
    `;
  }

  function redraw() {
    const pts = filteredPoints();
    const tc = getThemeColors();
    const W = Math.max(540, svgBox.clientWidth || 740);
    const H = 406;
    const padL = 58;
    const padR = 20;
    const padT = 18;
    const padB = 42;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const minLogX = -0.5;
    const maxLogX = 5.35;
    const minLogY = -1.5;
    const maxLogY = 3.58;

    const xOf = (ai) => {
      const lx = Math.log10(Math.max(0.32, ai));
      return padL + ((lx - minLogX) / (maxLogX - minLogX)) * plotW;
    };
    const yOf = (tf) => {
      const ly = Math.log10(Math.max(0.032, tf));
      return padT + plotH - ((ly - minLogY) / (maxLogY - minLogY)) * plotH;
    };

    let grid = '';
    for (let e = 0; e <= 5; e++) {
      const v = 10 ** e;
      const x = xOf(v);
      grid += `
        <line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="${tc.grid}" stroke-width="1"/>
        <text x="${x}" y="${padT + plotH + 15}" text-anchor="middle" font-size="10.5" fill="${tc.axis}" font-family="var(--font-mono)">${v >= 1000 ? `${v / 1000}K` : v}</text>`;
    }
    for (let e = -1; e <= 3; e++) {
      const v = 10 ** e;
      const y = yOf(v);
      grid += `
        <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${tc.grid}" stroke-width="1"/>
        <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="${tc.axis}" font-family="var(--font-mono)">${v < 1 ? v.toFixed(1) : v}</text>`;
    }

    const aiStart = 10 ** minLogX;
    const maxCeilingTf = Math.max(...ceilings.map((c) => c.tflops), 1000);
    const aiTopBw = maxCeilingTf / (peakBw / 1000);
    const bwX1 = xOf(aiStart);
    const bwY1 = yOf(aiStart * (peakBw / 1000));
    const bwX2 = xOf(Math.min(10 ** maxLogX, aiTopBw));
    const bwY2 = yOf(Math.min(maxCeilingTf, (10 ** maxLogX) * (peakBw / 1000)));
    const bwAngle = (Math.atan2(bwY2 - bwY1, bwX2 - bwX1) * 180) / Math.PI;
    const bwLabelX = xOf(8);
    const bwLabelY = yOf(8 * (peakBw / 1000)) - 8;

    let roofs = `
      <line x1="${bwX1}" y1="${bwY1}" x2="${bwX2}" y2="${bwY2}" stroke="${tc.text}" stroke-width="2" stroke-linecap="round"/>
      <text x="${bwLabelX}" y="${bwLabelY}" transform="rotate(${bwAngle.toFixed(1)} ${bwLabelX} ${bwLabelY})"
            font-size="10.5" font-weight="600" fill="${tc.text}" font-family="var(--font-mono)">${peakBw} GB/s</text>`;

    ceilings.forEach((c) => {
      const ridgeAi = (c.tflops * 1000) / peakBw;
      const rx = xOf(ridgeAi);
      const ry = yOf(c.tflops);
      const xEnd = W - padR;
      const lbl = `${c.label} (${c.tflops} TF)`;
      const lw = lbl.length * 6.2 + 8;
      roofs += `
        <line x1="${rx}" y1="${ry}" x2="${xEnd}" y2="${ry}" stroke="${c.color}" stroke-width="1.8" stroke-dasharray="${c.key === data.active_precision ? '' : '6,4'}"/>
        <line x1="${rx}" y1="${ry}" x2="${rx}" y2="${padT + plotH}" stroke="${c.color}" stroke-width="1" stroke-dasharray="3,4" opacity="0.35"/>
        <circle cx="${rx}" cy="${ry}" r="3" fill="${c.color}"/>
        <rect x="${xEnd - lw - 4}" y="${ry - 14}" width="${lw}" height="13" rx="2" fill="${tc.bg}" fill-opacity="0.9"/>
        <text x="${xEnd - 7}" y="${ry - 4}" text-anchor="end" font-size="10" font-weight="600" fill="${c.color}" font-family="var(--font-mono)">${escHtml(lbl)}</text>`;
    });

    let dots = '';
    const sortedForDraw = [...pts].sort((a, b) => b.pct_time - a.pct_time);
    sortedForDraw.forEach((p) => {
      const cx = Math.max(padL + 4, Math.min(W - padR - 4, xOf(p.ai)));
      const cy = Math.max(padT + 4, Math.min(padT + plotH - 4, yOf(p.tflops)));
      const r = Math.max(4, Math.min(16, 3.6 + Math.sqrt(p.pct_time || 0) * 2.2));
      const col = p.phase === 'recompute' ? '#f29900' : CATEGORY_COLORS[p.category] || '#1a73e8';
      const isSel = state.selected && state.selected.node_id === p.node_id;
      dots += `
        <circle class="rf-dot" data-nid="${p.node_id}" cx="${cx}" cy="${cy}" r="${isSel ? r + 2 : r}"
                fill="${col}" fill-opacity="${isSel ? 0.95 : 0.72}"
                stroke="${isSel ? tc.text : '#ffffff'}" stroke-width="${isSel ? 2 : 1}" style="cursor:pointer"/>`;
    });

    svgBox.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="Roofline">
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="${tc.bg}" stroke="${tc.outline}" stroke-width="1"/>
        ${grid}
        ${roofs}
        ${dots}
        <text x="${padL + plotW / 2}" y="${H - 7}" text-anchor="middle" font-size="11.5" font-weight="500" fill="${tc.textMuted}">Operational Intensity (FLOP/B)</text>
        <text x="14" y="${padT + plotH / 2}" transform="rotate(-90 14 ${padT + plotH / 2})" text-anchor="middle" font-size="11.5" font-weight="500" fill="${tc.textMuted}">TFLOPS</text>
      </svg>`;

    const byId = new Map(pts.map((p) => [p.node_id, p]));
    svgBox.querySelectorAll('.rf-dot').forEach((c) => {
      c.addEventListener('mousemove', (e) => {
        const p = byId.get(Number(c.dataset.nid));
        if (!p) return;
        showTooltip(
          e.clientX,
          e.clientY,
          `<div class="tt-title">${escHtml(p.name)}</div>
           <div class="tt-row"><span class="tt-k">Scope</span><span class="tt-v">${escHtml(p.scope)}</span></div>
           <div class="tt-row"><span class="tt-k">AI</span><span class="tt-v">${p.ai.toFixed(1)} FLOP/B</span></div>
           <div class="tt-row"><span class="tt-k">Perf</span><span class="tt-v">${p.tflops.toFixed(2)} TF (${p.roofline_eff_pct.toFixed(0)}%)</span></div>
           <div class="tt-row"><span class="tt-k">BW</span><span class="tt-v">${p.gbps.toFixed(1)} GB/s</span></div>
           <div class="tt-row"><span class="tt-k">Time</span><span class="tt-v">${fmtMs(p.time_ms)} (${p.pct_time.toFixed(1)}%)</span></div>`
        );
      });
      c.addEventListener('mouseleave', hideTooltip);
      c.addEventListener('click', () => {
        state.selected = byId.get(Number(c.dataset.nid)) || state.selected;
        redraw();
      });
    });

    const catsPresent = [...new Set(pts.map((p) => p.category))];
    legendBox.innerHTML =
      catsPresent
        .map(
          (cat) => `
        <span class="legend-item">
          <span class="legend-dot" style="background:${CATEGORY_COLORS[cat] || '#1a73e8'};border-radius:50%"></span>
          <span>${escHtml(cat)}</span>
        </span>`
        )
        .join('') +
      `<span class="legend-item"><span class="legend-dot" style="background:#f29900;border-radius:50%"></span><span>@rc</span></span>`;

    tableBody.innerHTML = pts
      .slice(0, 20)
      .map(
        (p) => `
      <tr class="rf-row ${state.selected && state.selected.node_id === p.node_id ? 'selected' : ''}" data-nid="${p.node_id}" style="cursor:pointer">
        <td>
          <div>${escHtml(p.name)}</div>
          <div class="mono" style="font-size:10.5px;color:var(--mat-sys-on-surface-variant)">${escHtml(p.scope)}</div>
        </td>
        <td>${phaseBadgeHtml(p.phase)}</td>
        <td>${precisionBadgeHtml(p.precision)}</td>
        <td class="num mono">${p.ai.toFixed(1)}</td>
        <td class="num mono">${p.tflops.toFixed(1)}</td>
        <td class="num mono">${p.gbps.toFixed(1)}</td>
        <td class="num mono">${p.roofline_eff_pct.toFixed(0)}%</td>
        <td class="num mono">${fmtMs(p.time_ms)}</td>
        <td>${boundBadgeHtml(p.boundness)}</td>
      </tr>`
      )
      .join('');

    tableBody.querySelectorAll('.rf-row').forEach((tr) => {
      tr.addEventListener('click', () => {
        state.selected = byId.get(Number(tr.dataset.nid)) || state.selected;
        redraw();
      });
    });

    renderInspector();
  }

  container.querySelectorAll('#rf-phase-pills .seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('#rf-phase-pills .seg-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.phase = btn.dataset.phase;
      redraw();
    });
  });

  redraw();
}
