/* Input Pipeline: raw packing, tokenization, prefetch, and host wait telemetry */

import { escHtml, fmtBytes, fmtMs, fmtNum, getThemeColors, hideTooltip, showTooltip } from './format.js';

export function renderInputPipeline(container, data) {
  const perStep = data.per_step || [];
  const packPct = Number(data.packing_util_pct || 100);
  const lossPct = Number(data.loss_density_pct || 98);
  const waitMs = Number(data.avg_wait_ms || 0);
  const stallPct = Number(data.avg_stall_pct || 0);
  const tokRate = Number(data.tokenize_tok_s || 0);
  const ringSlots = Number(data.ring_slots || 0);
  const ringDepth = Number(data.ring_depth || 0);
  const graceWorkers = Number(data.grace_workers || 20);

  container.classList.remove('full-bleed');
  container.innerHTML = `
    <div class="view-bar">
      <div>
        <span class="view-title">Input Pipeline</span>
        <span class="view-meta mono">${escHtml(data.source_kind || 'dataset')} &middot; ${graceWorkers} threads</span>
      </div>
    </div>

    <section class="metric-strip metric-strip-4">
      <div class="metric-cell">
        <div class="metric-k">Packing</div>
        <div class="metric-v">${packPct.toFixed(2)}<span class="unit">%</span></div>
        <div class="metric-sub">loss density ${lossPct.toFixed(1)}% · ${Number(data.avg_docs_per_batch || 1).toFixed(1)} docs/step</div>
      </div>
      <div class="metric-cell">
        <div class="metric-k">Tokenize</div>
        <div class="metric-v">${tokRate > 0 ? fmtNum(tokRate) : 'pre-tok'} <span class="unit">${tokRate > 0 ? 'tok/s' : ''}</span></div>
        <div class="metric-sub">${data.rust_tokenizer ? 'rust fast' : 'stream'} · ${graceWorkers} threads</div>
      </div>
      <div class="metric-cell">
        <div class="metric-k">Prefetch Ring</div>
        <div class="metric-v">${ringDepth} <span class="unit">/ ${ringSlots} slots</span></div>
        <div class="metric-sub">pinned ${data.pinned_memory ? 'on' : 'off'} · fadvise ${fmtBytes(data.fadvise_bytes_evicted || 0)}</div>
      </div>
      <div class="metric-cell">
        <div class="metric-k">Host Wait</div>
        <div class="metric-v">${fmtMs(waitMs)}</div>
        <div class="metric-sub">${stallPct.toFixed(2)}% of step</div>
      </div>
    </section>

    <div class="overview-grid">
      <div class="col-stack">
        <section class="panel">
          <div class="panel-header"><h2 class="panel-title">Pipeline Config</h2></div>
          <table class="kv-table">
            <tr><td>Source</td><td class="mono">${escHtml(data.source_kind || 'synthetic')}</td></tr>
            <tr><td>Tokenizer</td><td class="mono">${data.rust_tokenizer ? 'rust encode_batch_fast' : 'pre-tokenized / py'}</td></tr>
            <tr><td>Workers</td><td class="mono">${graceWorkers}</td></tr>
            <tr><td>Ring Slots / Prefetch</td><td class="mono">${ringSlots} / ${ringDepth}</td></tr>
            <tr><td>Max Docs / Batch</td><td class="mono">${data.max_docs || 128}</td></tr>
            <tr><td>Pinned Memory</td><td class="mono">${data.pinned_memory ? 'yes' : 'no'}</td></tr>
            <tr><td>FADV Evicted</td><td class="mono">${fmtBytes(data.fadvise_bytes_evicted || 0)} (${data.fadvise_calls || 0})</td></tr>
          </table>
        </section>
      </div>

      <div class="col-stack">
        <section class="panel">
          <div class="panel-header"><h2 class="panel-title">GPU Active vs Host Wait</h2></div>
          <div id="ip-stall-chart" style="width:100%;"></div>
        </section>

        <section class="panel">
          <div class="panel-header"><h2 class="panel-title">Per-Step Packing</h2></div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Step</th>
                  <th class="num">Docs</th>
                  <th class="num">Real / Cap Tokens</th>
                  <th class="num">Pack %</th>
                  <th class="num">Loss %</th>
                  <th class="num">Wait</th>
                  <th class="num">Stall %</th>
                </tr>
              </thead>
              <tbody>
                ${perStep
                  .map(
                    (s) => `
                  <tr>
                    <td class="mono">#${s.step_idx}</td>
                    <td class="num mono">${s.num_docs}</td>
                    <td class="num mono">${fmtNum(s.tokens_real)} / ${fmtNum(s.tokens_total)}</td>
                    <td class="num">
                      <span class="pct-cell">
                        <span class="pct-track"><span class="pct-fill" style="width:${s.packing_util_pct}%;background:#188038"></span></span>
                        <span class="mono">${s.packing_util_pct.toFixed(1)}%</span>
                      </span>
                    </td>
                    <td class="num mono">${s.loss_density_pct.toFixed(1)}%</td>
                    <td class="num mono">${fmtMs(s.wait_ms)}</td>
                    <td class="num mono">${s.stall_pct.toFixed(2)}%</td>
                  </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  `;

  _renderStallChart(container.querySelector('#ip-stall-chart'), perStep);
}

function _renderStallChart(box, perStep) {
  if (!box || !perStep.length) return;
  const tc = getThemeColors();
  const W = Math.max(440, box.clientWidth || 620);
  const H = 195;
  const padL = 50;
  const padR = 14;
  const padT = 16;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxMs = Math.max(...perStep.map((s) => s.gpu_ms + s.wait_ms), 1) * 1.15;

  let grid = '';
  for (let i = 0; i <= 4; i++) {
    const v = (maxMs * i) / 4;
    const y = padT + plotH - (plotH * i) / 4;
    grid += `
      <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${tc.grid}" stroke-width="1"/>
      <text x="${padL - 7}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="${tc.axis}" font-family="var(--font-mono)">${v >= 10 ? v.toFixed(0) : v.toFixed(1)}</text>`;
  }

  const slotW = plotW / perStep.length;
  const bw = Math.min(44, Math.max(16, slotW * 0.5));
  let bars = '';
  perStep.forEach((s, idx) => {
    const cx = padL + slotW * (idx + 0.5);
    const x = cx - bw / 2;
    const hGpu = (s.gpu_ms / maxMs) * plotH;
    const hWait = (s.wait_ms / maxMs) * plotH;
    const yGpu = padT + plotH - hGpu;
    const yWait = yGpu - hWait;

    bars += `
      <rect class="ip-bar" data-step="${s.step_idx}" data-gpu="${s.gpu_ms}" data-wait="${s.wait_ms}" data-stall="${s.stall_pct}"
            x="${x}" y="${yGpu}" width="${bw}" height="${Math.max(1, hGpu)}" fill="#188038"/>
      ${hWait > 0.4 ? `<rect class="ip-bar" data-step="${s.step_idx}" data-gpu="${s.gpu_ms}" data-wait="${s.wait_ms}" data-stall="${s.stall_pct}" x="${x}" y="${yWait}" width="${bw}" height="${hWait}" fill="#d93025"/>` : ''}
      <text x="${cx}" y="${H - 10}" text-anchor="middle" font-size="10.5" fill="${tc.axis}" font-family="var(--font-mono)">#${s.step_idx}</text>`;
  });

  box.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
      ${grid}
      ${bars}
    </svg>
    <div class="legend-grid" style="margin-top:2px">
      <span class="legend-item"><span class="legend-dot" style="background:#188038"></span>GPU active</span>
      <span class="legend-item"><span class="legend-dot" style="background:#d93025"></span>Host wait</span>
    </div>`;

  box.querySelectorAll('.ip-bar').forEach((r) => {
    r.addEventListener('mousemove', (e) => {
      showTooltip(
        e.clientX,
        e.clientY,
        `<div class="tt-title">Step ${r.dataset.step}</div>
         <div class="tt-row"><span class="tt-k">GPU active</span><span class="tt-v">${fmtMs(r.dataset.gpu)}</span></div>
         <div class="tt-row"><span class="tt-k">Host wait</span><span class="tt-v">${fmtMs(r.dataset.wait)} (${Number(r.dataset.stall).toFixed(2)}%)</span></div>`
      );
    });
    r.addEventListener('mouseleave', hideTooltip);
  });
}
