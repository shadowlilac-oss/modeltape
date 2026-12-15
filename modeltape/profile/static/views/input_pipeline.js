/* Tab 7: Input Pipeline Analyzer — modeltape.data Packing, Grace 20-Core Tokenization & Ring-Buffer Telemetry */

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

  const status =
    stallPct >= 15 ? { cls: 'critical', label: 'Input-Bound' }
    : stallPct >= 5 ? { cls: 'warning', label: 'Moderate Stall' }
    : { cls: 'healthy', label: 'Not Input-Bound' };

  container.classList.remove('full-bleed');
  container.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">Input Pipeline Analyzer</h1>
        <p class="page-subtitle">modeltape.data streaming bin-packer &middot; Grace ${graceWorkers}-core Rust tokenization &middot; zero-malloc ring buffer</p>
      </div>
      <div class="toolbar-group">
        <span class="chip ${status.cls === 'healthy' ? 'chip-mode live' : 'chip-hw'}">${status.label} (${stallPct.toFixed(1)}% stall)</span>
        <span class="chip chip-mode">Source: ${escHtml(data.source_kind || 'dataset')}</span>
      </div>
    </div>

    <section class="kpi-grid kpi-grid-4">
      <div class="kpi-card" style="--kpi-accent:#188038">
        <div class="kpi-label"><span>Packing Utilization</span><span>Best-Fit</span></div>
        <div class="kpi-value">${packPct.toFixed(2)}%</div>
        <div class="kpi-sub">
          Loss token density: <strong class="mono">${lossPct.toFixed(1)}%</strong><br>
          Avg docs/batch: <span class="mono">${Number(data.avg_docs_per_batch || 1).toFixed(1)} / ${data.max_docs || 128}</span>
        </div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, packPct)}%"></div></div>
      </div>

      <div class="kpi-card" style="--kpi-accent:#0b57d0">
        <div class="kpi-label"><span>Grace ${graceWorkers}-Core Tokenize</span><span>${data.rust_tokenizer ? 'Rust Fast' : 'Stream'}</span></div>
        <div class="kpi-value">${tokRate > 0 ? fmtNum(tokRate) : 'Pre-tok'} <span style="font-size:14px;font-weight:500">${tokRate > 0 ? 'tok/s' : ''}</span></div>
        <div class="kpi-sub">
          Zero-GIL Rust batch encoding<br>
          Workers: <strong class="mono">${graceWorkers} threads</strong> (no fork)
        </div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${tokRate > 0 ? Math.min(100, (tokRate / 2_500_000) * 100) : 100}%"></div></div>
      </div>

      <div class="kpi-card" style="--kpi-accent:#00897b">
        <div class="kpi-label"><span>Ring-Buffer Depth</span><span>0-Malloc</span></div>
        <div class="kpi-value">${ringDepth} <span style="font-size:14px;font-weight:500">prefetch (${ringSlots} slots)</span></div>
        <div class="kpi-sub">
          Pinned coherent slab: <strong class="mono">${data.pinned_memory ? 'YES' : 'CPU'}</strong><br>
          FADV_DONTNEED: <span class="mono">${fmtBytes(data.fadvise_bytes_evicted || 0)}</span>
        </div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, Math.max(20, ringDepth * 33))}%"></div></div>
      </div>

      <div class="kpi-card" style="--kpi-accent:${stallPct >= 15 ? '#d93025' : stallPct >= 5 ? '#f29900' : '#188038'}">
        <div class="kpi-label"><span>Step Stall Time</span><span>Host Wait</span></div>
        <div class="kpi-value">${fmtMs(waitMs)}</div>
        <div class="kpi-sub">
          Share of step: <strong class="mono">${stallPct.toFixed(2)}%</strong><br>
          Status: <strong>${status.label}</strong>
        </div>
        <div class="kpi-bar"><div class="kpi-bar-fill" style="width:${Math.min(100, stallPct * 2)}%"></div></div>
      </div>
    </section>

    <div class="overview-grid">
      <div class="col-stack">
        <section class="callout ${status.cls}">
          <div class="callout-header">
            <span>Input Pipeline Verdict</span>
            <span class="mono">${status.label}</span>
          </div>
          <div class="callout-body">
            <p class="callout-headline">
              ${
                stallPct < 5
                  ? `Grace ${graceWorkers}-core prefetching hides host I/O cleanly (${fmtMs(waitMs)} avg stall, ${packPct.toFixed(1)}% packed).`
                  : `Host input pipeline stalls account for ${stallPct.toFixed(1)}% (${fmtMs(waitMs)}/step).`
              }
            </p>
            <div class="rec-list">
              <div class="rec-item ${packPct < 95 ? 'medium' : 'healthy'}">
                <div class="rec-title">Bin-Packing Efficiency (${packPct.toFixed(1)}%)</div>
                <div class="rec-detail">
                  ${
                    packPct >= 95
                      ? 'Streaming Best-Fit Decreasing packer keeps padding slack under 5%, maximizing useful token compute.'
                      : 'Increase <code class="mono">pack_buffer_docs=256</code> and <code class="mono">max_open_bins=64</code> to reduce trailing padding slack.'
                  }
                </div>
              </div>
              <div class="rec-item info">
                <div class="rec-title">GB10 Unified Memory Page-Cache Hygiene</div>
                <div class="rec-detail">
                  <code class="mono">POSIX_FADV_DONTNEED</code> evicted <strong class="mono">${fmtBytes(data.fadvise_bytes_evicted || 0)}</strong> (${data.fadvise_calls || 0} calls) so multi-TB streaming corpora never crowd out GPU weights in the 128 GB unified RAM pool.
                </div>
              </div>
              <div class="rec-item ${ringDepth < 2 ? 'medium' : 'healthy'}">
                <div class="rec-title">Double-Buffered Async Ring Buffer</div>
                <div class="rec-detail">
                  Pre-allocated ${ringSlots || 3}-slot 256B-aligned contiguous slab transfers <code class="mono">(tokens, targets, pos, cu_seqlens)</code> with zero per-step malloc and full CUDA-Graph address stability.
                </div>
              </div>
            </div>
          </div>
        </section>

        <section class="card">
          <div class="card-header"><h2 class="card-title">Pipeline Configuration</h2></div>
          <table class="kv-table">
            <tr><td>Source Format</td><td class="mono">${escHtml(data.source_kind || 'synthetic')}</td></tr>
            <tr><td>Rust Tokenizer</td><td class="mono">${data.rust_tokenizer ? 'encode_batch_fast (Zero-GIL)' : 'Pre-tokenized / Python'}</td></tr>
            <tr><td>Grace Threads</td><td class="mono">${graceWorkers}</td></tr>
            <tr><td>Ring Slots / Prefetch</td><td class="mono">${ringSlots} slots / depth ${ringDepth}</td></tr>
            <tr><td>Pinned Coherent RAM</td><td class="mono">${data.pinned_memory ? 'Enabled' : 'Host Pageable'}</td></tr>
            <tr><td>FADV Evicted</td><td class="mono">${fmtBytes(data.fadvise_bytes_evicted || 0)}</td></tr>
          </table>
        </section>
      </div>

      <div class="col-stack">
        <section class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Per-Step GPU Active vs DataLoader Stall Time</h2>
              <span class="card-subtitle">Hover bars for exact host wait &amp; GPU compute duration</span>
            </div>
          </div>
          <div id="ip-stall-chart" style="width:100%;height:220px;"></div>
        </section>

        <section class="card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Per-Step Sequence Packing &amp; Loss Token Density</h2>
              <span class="card-subtitle">Real tokens, supervised loss tokens, and trailing slack per batch</span>
            </div>
          </div>
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Step</th>
                  <th class="num">Docs</th>
                  <th class="num">Real / Cap Tokens</th>
                  <th class="num">Pack Util%</th>
                  <th class="num">Loss Density%</th>
                  <th class="num">Wait (ms)</th>
                  <th class="num">Stall%</th>
                </tr>
              </thead>
              <tbody>
                ${perStep
                  .map(
                    (s) => `
                  <tr>
                    <td class="mono">Step ${s.step_idx}</td>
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
  const W = Math.max(460, box.clientWidth || 640);
  const H = 215;
  const padL = 54;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxMs = Math.max(...perStep.map((s) => s.gpu_ms + s.wait_ms), 1) * 1.15;

  let grid = '';
  for (let i = 0; i <= 4; i++) {
    const v = (maxMs * i) / 4;
    const y = padT + plotH - (plotH * i) / 4;
    grid += `
      <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${tc.grid}" stroke-width="1"/>
      <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="${tc.axis}" font-family="var(--font-mono)">${v >= 10 ? v.toFixed(0) : v.toFixed(1)}</text>`;
  }

  const slotW = plotW / perStep.length;
  const bw = Math.min(48, Math.max(16, slotW * 0.5));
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
      <text x="${cx}" y="${H - 12}" text-anchor="middle" font-size="11" fill="${tc.axis}" font-family="var(--font-mono)">Step ${s.step_idx}</text>`;
  });

  box.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">
      ${grid}
      ${bars}
    </svg>
    <div class="legend-grid" style="margin-top:0">
      <span class="legend-item"><span class="legend-dot" style="background:#188038"></span>GPU Active</span>
      <span class="legend-item"><span class="legend-dot" style="background:#d93025"></span>DataLoader Stall</span>
    </div>`;

  box.querySelectorAll('.ip-bar').forEach((r) => {
    r.addEventListener('mousemove', (e) => {
      showTooltip(
        e.clientX,
        e.clientY,
        `<div class="tt-title">Step ${r.dataset.step}</div>
         <div class="tt-row"><span class="tt-k">GPU Active</span><span class="tt-v">${fmtMs(r.dataset.gpu)}</span></div>
         <div class="tt-row"><span class="tt-k">DataLoader Stall</span><span class="tt-v">${fmtMs(r.dataset.wait)} (${Number(r.dataset.stall).toFixed(2)}%)</span></div>`
      );
    });
    r.addEventListener('mouseleave', hideTooltip);
  });
}
