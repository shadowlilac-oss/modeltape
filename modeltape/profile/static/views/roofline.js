/* Tab 3: Interactive Log-Log GB10 SM121A Roofline Model */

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

  container.classList.remove('full-bleed');
  container.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">GB10 SM121A Roofline Model</h1>
        <p class="page-subtitle">
          Log-log operational intensity vs achieved TFLOPS &middot;
          <strong>${peakBw} GB/s</strong> LPDDR5X ridge + BF16 (250) / MXFP8 (500) / NVFP4 (1000) / 2:4 Sparse (2000 TFLOPS)
        </p>
      </div>
      <div class="toolbar-group">
        <div class="pill-group" id="rf-phase-pills">
          <button class="pill-btn active" data-phase="all">All Ops (${allPoints.length})</button>
          <button class="pill-btn" data-phase="fwd">Forward</button>
          <button class="pill-btn" data-phase="bwd">Backward</button>
          <button class="pill-btn" data-phase="recompute">@recompute</button>
        </div>
      </div>
    </div>

    <div class="split-with-inspector">
      <div class="col-stack">
        <section class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Log-Log Operational Intensity vs Attained Performance</h2>
              <span class="card-subtitle">Bubble size &prop; % of GPU step time &middot; click any bubble to inspect headroom</span>
            </div>
          </div>
          <div id="roofline-svg-box" style="width:100%;height:420px;"></div>
          <div class="legend-grid" style="margin-top:8px" id="rf-legend"></div>
        </section>

        <section class="card">
          <div class="card-header">
            <h2 class="card-title">Top Roofline Ops by GPU Time</h2>
            <span class="card-subtitle">Click row to highlight on Roofline chart</span>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Op / Scope</th>
                  <th>Phase</th>
                  <th>Prec</th>
                  <th class="num">AI (FLOP/B)</th>
                  <th class="num">TFLOPS</th>
                  <th class="num">GB/s</th>
                  <th class="num">Roof Eff%</th>
                  <th class="num">Time</th>
                  <th>Bound</th>
                </tr>
              </thead>
              <tbody id="rf-table-body"></tbody>
            </table>
          </div>
        </section>
      </div>

      <aside class="card inspector-card" id="rf-inspector"></aside>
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
      inspector.innerHTML = `<div class="empty-state" style="min-height:180px">Click an op point on the Roofline plot to inspect</div>`;
      return;
    }
    const bwCapTf = (p.ai * peakBw) / 1000;
    const roofCap = Math.min(p.peak_tflops || 250, bwCapTf);
    const headroom = Math.max(0, roofCap - p.tflops);
    inspector.innerHTML = `
      <div class="card-header" style="margin-bottom:6px">
        <h3 class="card-title" style="word-break:break-word">${escHtml(p.name)}</h3>
        ${phaseBadgeHtml(p.phase)}
      </div>
      <div class="mono" style="font-size:11px;color:var(--mat-sys-on-surface-variant);margin-bottom:10px;word-break:break-all">${escHtml(p.scope)}</div>
      <div class="toolbar-group" style="margin-bottom:12px">
        ${precisionBadgeHtml(p.precision)}
        ${boundBadgeHtml(p.boundness)}
        ${spillBadgeHtml(p.spills)}
      </div>
      <table class="kv-table">
        <tr><td>Achieved Perf</td><td class="mono">${p.tflops.toFixed(2)} TFLOPS</td></tr>
        <tr><td>Roofline Ceiling</td><td class="mono">${roofCap.toFixed(2)} TFLOPS</td></tr>
        <tr><td>Roofline Efficiency</td><td class="mono">${p.roofline_eff_pct.toFixed(1)}%</td></tr>
        <tr><td>Headroom to Roof</td><td class="mono">+${headroom.toFixed(2)} TFLOPS</td></tr>
        <tr><td>Operational Intensity</td><td class="mono">${p.ai.toFixed(2)} FLOP/B</td></tr>
        <tr><td>Memory Bandwidth</td><td class="mono">${p.gbps.toFixed(1)} GB/s</td></tr>
        <tr><td>GPU Time</td><td class="mono">${fmtMs(p.time_ms)} (${p.pct_time.toFixed(2)}%)</td></tr>
        <tr><td>Kernel</td><td class="mono" style="font-size:11px">${escHtml(p.kernel)}</td></tr>
        <tr><td>SASS Class</td><td class="mono">${escHtml(p.sass_class)}</td></tr>
        <tr><td>Regs / SMEM</td><td class="mono">${p.regs} / ${p.smem_kb} KB</td></tr>
      </table>
    `;
  }

  function redraw() {
    const pts = filteredPoints();
    const tc = getThemeColors();
    const W = Math.max(560, svgBox.clientWidth || 760);
    const H = 415;
    const padL = 62;
    const padR = 24;
    const padT = 22;
    const padB = 46;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    // Log10 domain: AI in [10^-0.5, 10^5.35], TFLOPS in [10^-1.5, 3800] (extra right space for crisp ceiling labels!)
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

    // Grid lines
    let grid = '';
    for (let e = 0; e <= 5; e++) {
      const v = 10 ** e;
      const x = xOf(v);
      grid += `
        <line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="${tc.grid}" stroke-width="1"/>
        <text x="${x}" y="${padT + plotH + 17}" text-anchor="middle" font-size="11" fill="${tc.axis}" font-family="var(--font-mono)">${v >= 1000 ? `${v / 1000}K` : v}</text>`;
    }
    for (let e = -1; e <= 3; e++) {
      const v = 10 ** e;
      const y = yOf(v);
      grid += `
        <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${tc.grid}" stroke-width="1"/>
        <text x="${padL - 9}" y="${y + 4}" text-anchor="end" font-size="11" fill="${tc.axis}" font-family="var(--font-mono)">${v < 1 ? v.toFixed(1) : v}</text>`;
    }

    // Slanted 273 GB/s LPDDR5X memory bandwidth roof: TFLOPS = AI * 0.273
    const aiStart = 10 ** minLogX;
    const maxCeilingTf = Math.max(...ceilings.map((c) => c.tflops), 2000);
    const aiTopBw = maxCeilingTf / (peakBw / 1000);
    const bwX1 = xOf(aiStart);
    const bwY1 = yOf(aiStart * (peakBw / 1000));
    const bwX2 = xOf(Math.min(10 ** maxLogX, aiTopBw));
    const bwY2 = yOf(Math.min(maxCeilingTf, (10 ** maxLogX) * (peakBw / 1000)));
    const bwAngle = (Math.atan2(bwY2 - bwY1, bwX2 - bwX1) * 180) / Math.PI;
    const bwLabelX = xOf(8);
    const bwLabelY = yOf(8 * (peakBw / 1000)) - 9;

    let roofs = `
      <line x1="${bwX1}" y1="${bwY1}" x2="${bwX2}" y2="${bwY2}" stroke="${tc.text}" stroke-width="2.2" stroke-linecap="round"/>
      <text x="${bwLabelX}" y="${bwLabelY}" transform="rotate(${bwAngle.toFixed(1)} ${bwLabelX} ${bwLabelY})"
            font-size="11" font-weight="700" fill="${tc.text}" font-family="var(--font-mono)">GB10 LPDDR5X: ${peakBw} GB/s</text>`;

    // Horizontal precision compute ceilings + vertical dashed ridge drops + pill-backed labels
    ceilings.forEach((c) => {
      const ridgeAi = (c.tflops * 1000) / peakBw;
      const rx = xOf(ridgeAi);
      const ry = yOf(c.tflops);
      const xEnd = W - padR;
      const lbl = `${c.label} (${c.tflops} TF)`;
      const lw = lbl.length * 6.3 + 10;
      roofs += `
        <line x1="${rx}" y1="${ry}" x2="${xEnd}" y2="${ry}" stroke="${c.color}" stroke-width="2" stroke-dasharray="${c.key === data.active_precision ? '' : '6,4'}"/>
        <line x1="${rx}" y1="${ry}" x2="${rx}" y2="${padT + plotH}" stroke="${c.color}" stroke-width="1" stroke-dasharray="3,4" opacity="0.4"/>
        <circle cx="${rx}" cy="${ry}" r="3.5" fill="${c.color}"/>
        <rect x="${xEnd - lw - 4}" y="${ry - 15}" width="${lw}" height="14" rx="3" fill="${tc.bg}" fill-opacity="0.88"/>
        <text x="${xEnd - 8}" y="${ry - 4.5}" text-anchor="end" font-size="10.2" font-weight="700" fill="${c.color}" font-family="var(--font-mono)">${escHtml(lbl)}</text>`;
    });

    // Plot op points (largest bubbles underneath, selected highlighted on top)
    let dots = '';
    const sortedForDraw = [...pts].sort((a, b) => b.pct_time - a.pct_time);
    sortedForDraw.forEach((p) => {
      const cx = Math.max(padL + 4, Math.min(W - padR - 4, xOf(p.ai)));
      const cy = Math.max(padT + 4, Math.min(padT + plotH - 4, yOf(p.tflops)));
      const r = Math.max(4.5, Math.min(18, 3.8 + Math.sqrt(p.pct_time || 0) * 2.4));
      const col = p.phase === 'recompute' ? '#f29900' : CATEGORY_COLORS[p.category] || '#1a73e8';
      const isSel = state.selected && state.selected.node_id === p.node_id;
      dots += `
        <circle class="rf-dot" data-nid="${p.node_id}" cx="${cx}" cy="${cy}" r="${isSel ? r + 2.5 : r}"
                fill="${col}" fill-opacity="${isSel ? 0.95 : 0.72}"
                stroke="${isSel ? tc.text : '#ffffff'}" stroke-width="${isSel ? 2.5 : 1.2}" style="cursor:pointer"/>`;
    });

    svgBox.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="GB10 SM121A Roofline Chart">
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="${tc.bg}" stroke="${tc.outline}" stroke-width="1"/>
        ${grid}
        ${roofs}
        ${dots}
        <text x="${padL + plotW / 2}" y="${H - 8}" text-anchor="middle" font-size="12" font-weight="600" fill="${tc.text}">Operational Intensity (FLOPs / Byte — log scale)</text>
        <text x="16" y="${padT + plotH / 2}" transform="rotate(-90 16 ${padT + plotH / 2})" text-anchor="middle" font-size="12" font-weight="600" fill="${tc.text}">Achieved Performance (TFLOPS — log scale)</text>
      </svg>`;

    // Bind hover & click on bubbles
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
           <div class="tt-row"><span class="tt-k">Perf</span><span class="tt-v">${p.tflops.toFixed(2)} TFLOPS (${p.roofline_eff_pct.toFixed(0)}% roof)</span></div>
           <div class="tt-row"><span class="tt-k">Bandwidth</span><span class="tt-v">${p.gbps.toFixed(1)} GB/s</span></div>
           <div class="tt-row"><span class="tt-k">Time</span><span class="tt-v">${fmtMs(p.time_ms)} (${p.pct_time.toFixed(1)}%)</span></div>`
        );
      });
      c.addEventListener('mouseleave', hideTooltip);
      c.addEventListener('click', () => {
        state.selected = byId.get(Number(c.dataset.nid)) || state.selected;
        redraw();
      });
    });

    // Category legend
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
      `<span class="legend-item"><span class="legend-dot" style="background:#f29900;border-radius:50%"></span><span>@recompute</span></span>`;

    // Table body
    tableBody.innerHTML = pts
      .slice(0, 20)
      .map(
        (p) => `
      <tr class="rf-row ${state.selected && state.selected.node_id === p.node_id ? 'selected' : ''}" data-nid="${p.node_id}" style="cursor:pointer">
        <td>
          <div style="font-weight:600">${escHtml(p.name)}</div>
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

  container.querySelectorAll('#rf-phase-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      container.querySelectorAll('#rf-phase-pills .pill-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.phase = btn.dataset.phase;
      redraw();
    });
  });

  redraw();
}
