/* Precision & Hardware: Per-Precision MFU Breakdown + CUPTI L2 Cache, DRAM & Tensor Telemetry */

import {
  escHtml,
  fmtFlops,
  fmtMs,
  getThemeColors,
  hideTooltip,
  precisionBadgeHtml,
  showTooltip,
} from './format.js';

function _fmtOpt(val, suffix = '', digits = 1) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return 'N/A';
  return `${Number(val).toFixed(digits)}${suffix}`;
}

export function renderPrecisionHw(container, data) {
  const hwSpec = data.hardware || {};
  const peakBw = Number(hwSpec.peak_bw_gbps || 273.0);
  const maxClk = Number(hwSpec.max_sm_clock_mhz || 3003.0);
  const l2Mb = Number(hwSpec.l2_size_mb || 24.0);
  const precRows = data.precision_mfu || [];
  const tel = data.hardware_telemetry || { available: false, status: 'not_collected', reason: '' };
  const hasCupti = Boolean(tel.available);

  const overallMfu = Number(data.overall_mfu_pct || 0);
  const overallHfu = Number(data.overall_hfu_pct || 0);
  const effPeak = Number(data.effective_peak_tflops || 125);
  const modelTf = Number(data.achieved_model_tflops || 0);
  const logicalBw = Number(data.logical_bw_gbps || 0);

  const stepLabel = data.selected_step === 'all' ? 'avg (all steps)' : `step ${data.selected_step}`;

  const dramBwVal = hasCupti && tel.dram_bw_gbps != null ? tel.dram_bw_gbps : null;
  const dramSub =
    hasCupti && dramBwVal != null
      ? `${_fmtOpt(tel.dram_util_pct, '%')} of ${peakBw} GB/s` +
        (tel.dram_rx_gbps != null && tel.dram_tx_gbps != null
          ? ` · RX ${Number(tel.dram_rx_gbps).toFixed(0)} / TX ${Number(tel.dram_tx_gbps).toFixed(0)}`
          : '')
      : `logical ${logicalBw.toFixed(1)} GB/s (no CUPTI)`;

  const l2HitSub =
    hasCupti && tel.l2_amplification != null
      ? `L2 amp ${Number(tel.l2_amplification).toFixed(2)}\u00d7` +
        (tel.l2_miss_bw_gbps != null ? ` · miss ${Number(tel.l2_miss_bw_gbps).toFixed(0)} GB/s` : '')
      : `${l2Mb} MiB L2 cache`;

  const tfuSub = hasCupti
    ? `pipe ${_fmtOpt(tel.tensor_pipe_util_pct, '%')} · clk ${_fmtOpt(tel.clock_ratio_pct, '%')}`
    : tel.status || 'unavailable';

  container.classList.remove('full-bleed');
  container.innerHTML = `
    <div class="section-stack">
      <div class="view-bar" style="margin-bottom:0">
        <div>
          <span class="view-title">Precision &amp; Hardware</span>
          <span class="view-meta mono">${escHtml(hwSpec.short_name || 'GB10 SM121A')} &middot; ${escHtml(stepLabel)} &middot; ${hasCupti ? `CUPTI PM (${tel.num_samples || 0} samples)` : 'Analytical'}</span>
        </div>
      </div>

      <section class="metric-strip" style="margin-bottom:0" aria-label="Precision and hardware summary">
        <div class="metric-cell">
          <div class="metric-k">Avg MFU (time-wt)</div>
          <div class="metric-v">${overallMfu.toFixed(1)}<span class="unit">%</span></div>
          <div class="metric-sub">${modelTf.toFixed(1)} / ${effPeak.toFixed(0)} TF mixed ceiling · HFU ${overallHfu.toFixed(1)}%</div>
        </div>
        <div class="metric-cell">
          <div class="metric-k">HW Tensor TFU</div>
          <div class="metric-v">${hasCupti && tel.tfu_pct != null ? `${Number(tel.tfu_pct).toFixed(1)}<span class="unit">%</span>` : 'N/A'}</div>
          <div class="metric-sub">${escHtml(tfuSub)}</div>
        </div>
        <div class="metric-cell">
          <div class="metric-k">L2 Cache Util</div>
          <div class="metric-v">${hasCupti && tel.l2_util_pct != null ? `${Number(tel.l2_util_pct).toFixed(1)}<span class="unit">%</span>` : 'N/A'}</div>
          <div class="metric-sub">${hasCupti && tel.l2_bw_gbps != null ? `${Number(tel.l2_bw_gbps).toFixed(1)} GB/s L2 BW` : `${l2Mb} MiB unified L2`}</div>
        </div>
        <div class="metric-cell">
          <div class="metric-k">L2 Hit Rate</div>
          <div class="metric-v">${hasCupti && tel.l2_hit_rate_pct != null ? `${Number(tel.l2_hit_rate_pct).toFixed(1)}<span class="unit">%</span>` : 'N/A'}</div>
          <div class="metric-sub">${escHtml(l2HitSub)}</div>
        </div>
        <div class="metric-cell">
          <div class="metric-k">${hasCupti && dramBwVal != null ? 'DRAM BW (HW)' : 'DRAM BW'}</div>
          <div class="metric-v">${dramBwVal != null ? `${Number(dramBwVal).toFixed(1)} <span class="unit">GB/s</span>` : 'N/A'}</div>
          <div class="metric-sub">${escHtml(dramSub)}</div>
        </div>
        <div class="metric-cell">
          <div class="metric-k">SM Clock</div>
          <div class="metric-v">${hasCupti && tel.sm_clock_mhz != null ? `${Number(tel.sm_clock_mhz).toFixed(0)} <span class="unit">MHz</span>` : 'N/A'}</div>
          <div class="metric-sub">${hasCupti && tel.clock_ratio_pct != null ? `${Number(tel.clock_ratio_pct).toFixed(1)}% of ${maxClk.toFixed(0)} MHz` : `max ${maxClk.toFixed(0)} MHz`}</div>
        </div>
      </section>

      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Per-Precision MFU Breakdown</h2>
          <span class="panel-meta mono">${precRows.length} active precision${precRows.length === 1 ? '' : 's'} &middot; &Sigma; Step MFU = ${overallMfu.toFixed(2)}%</span>
        </div>

        ${
          precRows.length
            ? `
          <div class="stacked-bar-track" id="phw-time-bar" style="margin-bottom:10px">
            ${precRows
              .filter((r) => r.pct_gpu_time > 0.2)
              .map(
                (r) => `
              <div class="stacked-seg phw-seg" style="width:${r.pct_gpu_time}%;background:${r.color}"
                   data-label="${escHtml(r.label)}" data-ms="${r.time_ms}" data-pct="${r.pct_gpu_time}"
                   data-amfu="${r.active_mfu_pct}" data-smfu="${r.step_mfu_contrib_pct}">
                ${r.pct_gpu_time >= 9 ? `${escHtml(r.short_label)} ${r.pct_gpu_time.toFixed(0)}%` : ''}
              </div>`
              )
              .join('')}
          </div>

          <div class="table-wrap">
            <table class="data-table" id="phw-prec-table">
              <thead>
                <tr>
                  <th>Precision</th>
                  <th>SASS</th>
                  <th class="num">Ops</th>
                  <th class="num">Active Time</th>
                  <th class="num">% Step</th>
                  <th class="num">FLOPs (% Share)</th>
                  <th class="num">Active TF</th>
                  <th class="num">Chip Peak</th>
                  <th class="num">Active MFU</th>
                  <th class="num">Step MFU Share</th>
                </tr>
              </thead>
              <tbody>
                ${precRows
                  .map(
                    (r) => `
                  <tr>
                    <td>
                      <span class="legend-item">
                        <span class="legend-dot" style="background:${r.color}"></span>
                        ${precisionBadgeHtml(r.precision)}
                        <span style="color:var(--mat-sys-on-surface-variant);font-size:11.5px">${escHtml(r.label)}</span>
                      </span>
                    </td>
                    <td class="mono" style="font-size:11px">${escHtml(r.sass_class)}</td>
                    <td class="num mono">${r.op_count}</td>
                    <td class="num mono">${fmtMs(r.time_ms)}</td>
                    <td class="num mono">${r.pct_step_time.toFixed(1)}%</td>
                    <td class="num mono">${fmtFlops(r.useful_flops)} (${Number(r.pct_flops || 0).toFixed(1)}%)</td>
                    <td class="num mono">${r.achieved_tflops.toFixed(1)} TF</td>
                    <td class="num mono">${r.peak_tflops.toFixed(0)} TF</td>
                    <td class="num">
                      <span class="pct-cell">
                        <span class="pct-track"><span class="pct-fill" style="width:${Math.min(100, r.active_mfu_pct)}%;background:${r.color}"></span></span>
                        <span class="mono">${r.active_mfu_pct.toFixed(1)}%</span>
                      </span>
                    </td>
                    <td class="num mono" style="font-weight:600">${r.step_mfu_contrib_pct.toFixed(2)}%</td>
                  </tr>`
                  )
                  .join('')}
              </tbody>
              <tfoot>
                <tr style="font-weight:600;border-top:1px solid var(--mat-sys-outline-variant)">
                  <td>Mixed-Precision Avg</td>
                  <td class="mono" style="font-size:11px">${precRows.length} precisions</td>
                  <td class="num mono">${precRows.reduce((s, r) => s + r.op_count, 0)}</td>
                  <td class="num mono">${fmtMs(data.gpu_active_ms)}</td>
                  <td class="num mono">${((100 * (data.gpu_active_ms || 0)) / Math.max(1e-6, data.step_time_ms || 1)).toFixed(1)}%</td>
                  <td class="num mono">${fmtFlops(data.useful_flops)} (100%)</td>
                  <td class="num mono">${modelTf.toFixed(1)} TF</td>
                  <td class="num mono" title="FLOP-share weighted ceiling: sum(F_p) / sum(F_p / P_p)">${effPeak.toFixed(0)} TF</td>
                  <td class="num mono">&mdash;</td>
                  <td class="num mono" style="color:var(--mat-sys-primary)">${overallMfu.toFixed(2)}%</td>
                </tr>
              </tfoot>
            </table>
          </div>`
            : `<div class="empty-state" style="min-height:100px">No compute ops recorded</div>`
        }
      </section>

      ${
        hasCupti
          ? _renderCuptiPanelsHtml(tel, peakBw, maxClk, l2Mb, logicalBw)
          : _renderUnavailableHtml(tel, logicalBw, peakBw)
      }
    </div>
  `;

  container.querySelectorAll('.phw-seg').forEach((seg) => {
    seg.addEventListener('mousemove', (e) => {
      showTooltip(
        e.clientX,
        e.clientY,
        `<div class="tt-title">${escHtml(seg.dataset.label)}</div>
         <div class="tt-row"><span class="tt-k">GPU Time</span><span class="tt-v">${fmtMs(seg.dataset.ms)} (${Number(seg.dataset.pct).toFixed(1)}%)</span></div>
         <div class="tt-row"><span class="tt-k">Active MFU</span><span class="tt-v">${Number(seg.dataset.amfu).toFixed(1)}%</span></div>
         <div class="tt-row"><span class="tt-k">Step MFU Share</span><span class="tt-v">${Number(seg.dataset.smfu).toFixed(2)}%</span></div>`
      );
    });
    seg.addEventListener('mouseleave', hideTooltip);
  });

  if (hasCupti && (tel.samples || []).length >= 2) {
    _renderTelemetryTimeSeries(container.querySelector('#phw-ts-chart'), tel.samples);
  }
}

function _gaugeRow(label, valueStr, pct, color) {
  const w = Math.max(0, Math.min(100, Number(pct || 0)));
  return `
    <tr>
      <td>${escHtml(label)}</td>
      <td style="width:42%">
        <span class="pct-track" style="width:100%;display:inline-block;vertical-align:middle">
          <span class="pct-fill" style="width:${w}%;background:${color}"></span>
        </span>
      </td>
      <td class="num mono" style="white-space:nowrap">${escHtml(valueStr)}</td>
    </tr>`;
}

function _renderCuptiPanelsHtml(tel, peakBw, maxClk, l2Mb, logicalBw) {
  const dramSrcLabel =
    tel.dram_bw_source === 'ctc_lpddr5x'
      ? 'Unified LPDDR5X (C2C RX+TX)'
      : tel.dram_bw_source === 'dram'
      ? 'Hardware DRAM'
      : 'L2 Miss Traffic Est.';

  return `
    <div class="two-col-row">
      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">L2 Cache &amp; Memory Hierarchy</h2>
          <span class="panel-meta mono">${escHtml(tel.chip_name || 'GB20B')} &middot; ${l2Mb} MiB L2</span>
        </div>
        <table class="kv-table">
          ${_gaugeRow('L2 Sector Util', _fmtOpt(tel.l2_util_pct, '%'), tel.l2_util_pct, '#00897b')}
          ${_gaugeRow('L2 Sector Hit Rate', _fmtOpt(tel.l2_hit_rate_pct, '%'), tel.l2_hit_rate_pct, '#188038')}
          ${_gaugeRow(`DRAM BW (${dramSrcLabel})`, `${_fmtOpt(tel.dram_bw_gbps, ' GB/s')} (${_fmtOpt(tel.dram_util_pct, '%')})`, tel.dram_util_pct, '#1a73e8')}
          <tr><td>L2 Bandwidth</td><td></td><td class="num mono">${_fmtOpt(tel.l2_bw_gbps, ' GB/s')}</td></tr>
          <tr><td>L2 Miss Traffic</td><td></td><td class="num mono">${_fmtOpt(tel.l2_miss_bw_gbps, ' GB/s')}</td></tr>
          ${
            tel.dram_rx_gbps != null && tel.dram_tx_gbps != null
              ? `<tr><td>C2C RX / TX</td><td></td><td class="num mono">${Number(tel.dram_rx_gbps).toFixed(1)} / ${Number(tel.dram_tx_gbps).toFixed(1)} GB/s</td></tr>`
              : ''
          }
          <tr><td>L2 Amplification (L2 / DRAM)</td><td></td><td class="num mono">${tel.l2_amplification != null ? `${Number(tel.l2_amplification).toFixed(2)}\u00d7` : 'N/A'}</td></tr>
          <tr><td>Analytical Logical Tensor BW</td><td></td><td class="num mono">${logicalBw.toFixed(1)} GB/s</td></tr>
        </table>
      </section>

      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Tensor Core Pipe &amp; Clock (TFU)</h2>
          <span class="panel-meta mono">${tel.num_samples || 0} samples @ ${Number(tel.sampling_interval_ms || 0).toFixed(1)} ms</span>
        </div>
        <table class="kv-table">
          ${_gaugeRow('Hardware TFU (Pipe \u00d7 Clk)', _fmtOpt(tel.tfu_pct, '%'), tel.tfu_pct, '#e37400')}
          ${_gaugeRow('Tensor Pipe Active', _fmtOpt(tel.tensor_pipe_util_pct, '%'), tel.tensor_pipe_util_pct, '#9334e6')}
          ${_gaugeRow('HMMA Subpipe', _fmtOpt(tel.hmma_pipe_util_pct, '%'), tel.hmma_pipe_util_pct, '#1a73e8')}
          ${_gaugeRow('IMMA / Low-Bit Subpipe', _fmtOpt(tel.imma_pipe_util_pct, '%'), tel.imma_pipe_util_pct, '#e37400')}
          ${_gaugeRow('SM Clock Ratio', `${_fmtOpt(tel.sm_clock_mhz, ' MHz', 0)} / ${maxClk.toFixed(0)} (${_fmtOpt(tel.clock_ratio_pct, '%')})`, tel.clock_ratio_pct, '#188038')}
          <tr><td>HW Buffer Overflow</td><td></td><td class="num mono">${tel.overflow ? 'yes' : 'none'}</td></tr>
          <tr><td>Peak LPDDR5X Ceiling</td><td></td><td class="num mono">${peakBw} GB/s</td></tr>
        </table>
      </section>
    </div>

    ${
      (tel.samples || []).length >= 2
        ? `
      <section class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Hardware Counter Timeline</h2>
          <div class="legend-grid" style="margin:0">
            <span class="legend-item"><span class="legend-dot" style="background:#00897b"></span>L2 Util %</span>
            <span class="legend-item"><span class="legend-dot" style="background:#188038"></span>L2 Hit %</span>
            <span class="legend-item"><span class="legend-dot" style="background:#1a73e8"></span>DRAM Util %</span>
            <span class="legend-item"><span class="legend-dot" style="background:#e37400"></span>Tensor Pipe %</span>
          </div>
        </div>
        <div id="phw-ts-chart" style="width:100%;height:220px"></div>
      </section>`
        : ''
    }`;
}

function _renderUnavailableHtml(tel, logicalBw, peakBw) {
  return `
    <section class="panel">
      <div class="panel-header">
        <h2 class="panel-title">Hardware PMU Telemetry (CUPTI)</h2>
        <span class="panel-meta mono">${escHtml(tel.status || 'unavailable')}</span>
      </div>
      <div style="font-size:12.5px;color:var(--mat-sys-on-surface-variant);line-height:1.5;margin-bottom:10px">
        ${escHtml(tel.reason || 'Live CUPTI PM Sampling counters were not captured for this profile run.')}
      </div>
      <table class="kv-table">
        <tr><td>Analytical Logical Tensor BW</td><td class="mono">${logicalBw.toFixed(1)} GB/s (includes L2-cached &amp; reused tensor traffic)</td></tr>
        <tr><td>Chip LPDDR5X Peak Ceiling</td><td class="mono">${peakBw} GB/s</td></tr>
      </table>
    </section>`;
}

function _renderTelemetryTimeSeries(box, samples) {
  if (!box || !samples || samples.length < 2) return;
  const tc = getThemeColors();
  const W = Math.max(520, box.clientWidth || 860);
  const H = 216;
  const padL = 44;
  const padR = 16;
  const padT = 14;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const tMax = Math.max(...samples.map((s) => Number(s.t_ms || 0)), 1);
  const xOf = (t) => padL + (t / tMax) * plotW;
  const yOf = (pct) => padT + plotH - (Math.max(0, Math.min(100, Number(pct || 0))) / 100) * plotH;

  let grid = '';
  for (let p = 0; p <= 100; p += 25) {
    const y = yOf(p);
    grid += `
      <line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="${tc.grid}" stroke-width="1"/>
      <text x="${padL - 6}" y="${y + 3.5}" text-anchor="end" font-size="10" fill="${tc.axis}" font-family="var(--font-mono)">${p}%</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const t = (tMax * i) / 4;
    const x = xOf(t);
    grid += `
      <line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="${tc.grid}" stroke-width="1" stroke-dasharray="2,3"/>
      <text x="${x}" y="${H - 8}" text-anchor="middle" font-size="10" fill="${tc.axis}" font-family="var(--font-mono)">${fmtMs(t)}</text>`;
  }

  const lines = [
    { key: 'l2_util_pct', color: '#00897b' },
    { key: 'l2_hit_rate_pct', color: '#188038' },
    { key: 'dram_util_pct', color: '#1a73e8' },
    { key: 'tensor_pipe_util_pct', color: '#e37400' },
  ];

  let paths = '';
  lines.forEach(({ key, color }) => {
    const pts = samples.filter((s) => s[key] != null);
    if (pts.length < 2) return;
    const d = pts.map((s, i) => `${i === 0 ? 'M' : 'L'} ${xOf(s.t_ms).toFixed(1)} ${yOf(s[key]).toFixed(1)}`).join(' ');
    paths += `<path d="${d}" fill="none" stroke="${color}" stroke-width="1.8" stroke-linejoin="round"/>`;
  });

  box.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" role="img" aria-label="Hardware counter timeline">
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="${tc.bg}" stroke="${tc.outline}" stroke-width="1"/>
      ${grid}
      ${paths}
      <line id="phw-cursor" x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="${tc.axis}" stroke-width="1" stroke-dasharray="3,3" visibility="hidden"/>
      <rect id="phw-hover-area" x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair"/>
    </svg>`;

  const cursor = box.querySelector('#phw-cursor');
  const hover = box.querySelector('#phw-hover-area');
  hover?.addEventListener('mousemove', (e) => {
    const rect = hover.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const idx = Math.min(samples.length - 1, Math.round(frac * (samples.length - 1)));
    const s = samples[idx];
    const cx = xOf(s.t_ms);
    cursor.setAttribute('x1', cx.toFixed(1));
    cursor.setAttribute('x2', cx.toFixed(1));
    cursor.setAttribute('visibility', 'visible');
    showTooltip(
      e.clientX,
      e.clientY,
      `<div class="tt-title">t = ${fmtMs(s.t_ms)}</div>
       <div class="tt-row"><span class="tt-k">L2 Util</span><span class="tt-v">${_fmtOpt(s.l2_util_pct, '%')} (${_fmtOpt(s.l2_bw_gbps, ' GB/s', 0)})</span></div>
       <div class="tt-row"><span class="tt-k">L2 Hit</span><span class="tt-v">${_fmtOpt(s.l2_hit_rate_pct, '%')}</span></div>
       <div class="tt-row"><span class="tt-k">DRAM BW</span><span class="tt-v">${_fmtOpt(s.dram_bw_gbps, ' GB/s')} (${_fmtOpt(s.dram_util_pct, '%')})</span></div>
       <div class="tt-row"><span class="tt-k">Tensor Pipe</span><span class="tt-v">${_fmtOpt(s.tensor_pipe_util_pct, '%')}</span></div>
       <div class="tt-row"><span class="tt-k">SM Clock</span><span class="tt-v">${_fmtOpt(s.sm_clock_mhz, ' MHz', 0)}</span></div>`
    );
  });
  hover?.addEventListener('mouseleave', () => {
    cursor?.setAttribute('visibility', 'hidden');
    hideTooltip();
  });
}
