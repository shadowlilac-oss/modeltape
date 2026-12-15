/* Shared formatters, badges, theme colors, and floating tooltip helpers. */

export function escHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function fmtBytes(bytes) {
  const b = Number(bytes || 0);
  if (b <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let idx = 0;
  let val = b;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val >= 100 ? val.toFixed(0) : val >= 10 ? val.toFixed(1) : val.toFixed(2)} ${units[idx]}`;
}

export function fmtMs(ms) {
  const v = Number(ms || 0);
  if (v === 0) return '0 ms';
  if (v < 0.1) return `${(v * 1000).toFixed(1)} µs`;
  if (v < 10) return `${v.toFixed(2)} ms`;
  if (v < 1000) return `${v.toFixed(1)} ms`;
  return `${(v / 1000).toFixed(2)} s`;
}

export function fmtNum(n) {
  const v = Number(n || 0);
  if (v >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return String(Math.round(v));
}

export function fmtFlops(f) {
  const v = Number(f || 0);
  if (v >= 1e12) return `${(v / 1e12).toFixed(2)} TFLOPs`;
  if (v >= 1e9) return `${(v / 1e9).toFixed(2)} GFLOPs`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)} MFLOPs`;
  return `${Math.round(v)} FLOPs`;
}

export function precLabel(p) {
  const map = {
    nvfp4: 'NVFP4',
    nvfp4_sparse: 'NVFP4-SP',
    mxfp8: 'MXFP8',
    mxfp8_sparse: 'MXFP8-SP',
    bf16: 'BF16',
    f16: 'FP16',
    f32: 'FP32',
    'zero-copy': 'ALIAS',
  };
  return map[String(p || 'bf16').toLowerCase()] || String(p || '').toUpperCase();
}

export function precisionBadgeHtml(p) {
  const key = String(p || 'bf16').toLowerCase();
  return `<span class="badge badge-${escHtml(key)}">${escHtml(precLabel(key))}</span>`;
}

export function spillBadgeHtml(spills) {
  const s = Number(spills || 0);
  if (s === 0) {
    return `<span class="badge badge-spill-ok" title="SM121A 0-spill gate passed">0B spill</span>`;
  }
  return `<span class="badge badge-spill-err" title="Register spill detected!">${s}B SPILL</span>`;
}

export function boundBadgeHtml(b) {
  const k = String(b || 'Memory').toLowerCase();
  return `<span class="badge badge-${escHtml(k)}">${escHtml(b || 'Memory')}</span>`;
}

export function phaseBadgeHtml(phase) {
  const p = String(phase || 'fwd').toLowerCase();
  const lbl = p === 'recompute' ? '@RECOMP' : p.toUpperCase();
  return `<span class="badge badge-${escHtml(p)}">${escHtml(lbl)}</span>`;
}

export const CATEGORY_COLORS = {
  GEMM: '#1a73e8',
  Attention: '#e37400',
  'Linear Attn': '#00897b',
  MoE: '#9334e6',
  'Loss / CE': '#d93025',
  'Norm / RoPE': '#188038',
  'Memory / Embed': '#0288d1',
  Elementwise: '#5f6368',
  Collective: '#c2185b',
  'Grad Accum': '#795548',
  DataLoader: '#00796b',
  Optimizer: '#f57c00',
};

export function getThemeColors() {
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  const style = getComputedStyle(document.documentElement);
  const v = (name, fallback) => style.getPropertyValue(name).trim() || fallback;
  return {
    dark,
    bg: v('--chart-bg', dark ? '#171a20' : '#ffffff'),
    surface: v('--mat-sys-surface', dark ? '#1b1e23' : '#ffffff'),
    surfaceLow: v('--mat-sys-surface-container-low', dark ? '#17191e' : '#f8fafd'),
    surfaceMid: v('--mat-sys-surface-container', dark ? '#1f2228' : '#f0f4f9'),
    text: v('--mat-sys-on-surface', dark ? '#e6e1e5' : '#1f1f1f'),
    textMuted: v('--mat-sys-on-surface-variant', dark ? '#b8bdc7' : '#444746'),
    grid: v('--chart-grid', dark ? '#2c313b' : '#e3e8ef'),
    axis: v('--chart-axis', dark ? '#9aa0a6' : '#5f6368'),
    outline: v('--mat-sys-outline-variant', dark ? '#343842' : '#d4d9e1'),
    primary: v('--mat-sys-primary', dark ? '#a8c7fa' : '#0b57d0'),
    primaryContainer: v('--mat-sys-primary-container', dark ? '#0842a0' : '#d3e3fd'),
    warning: v('--mat-sys-warning', dark ? '#ffb866' : '#b06000'),
    error: v('--mat-sys-error', dark ? '#f2b8b5' : '#b3261e'),
    success: v('--mat-sys-success', dark ? '#6ddb7d' : '#146c2e'),
    bandRecomp: v('--chart-band-recomp', dark ? 'rgba(255,184,102,0.12)' : 'rgba(242,153,0,0.11)'),
    bandBwd: v('--chart-band-bwd', dark ? 'rgba(168,199,250,0.06)' : 'rgba(11,87,208,0.045)'),
  };
}

let _tooltipEl = null;
function _getTooltip() {
  if (!_tooltipEl) _tooltipEl = document.getElementById('global-tooltip');
  return _tooltipEl;
}

export function showTooltip(x, y, html) {
  const el = _getTooltip();
  if (!el) return;
  el.innerHTML = html;
  el.hidden = false;
  const pad = 14;
  const w = el.offsetWidth || 240;
  const h = el.offsetHeight || 100;
  let left = x + pad;
  let top = y + pad;
  if (left + w > window.innerWidth - 10) left = Math.max(8, x - w - pad);
  if (top + h > window.innerHeight - 10) top = Math.max(8, y - h - pad);
  el.style.left = `${left}px`;
  el.style.top = `${top}px`;
}

export function hideTooltip() {
  const el = _getTooltip();
  if (el) el.hidden = true;
}

export function setupHiDpiCanvas(canvas, cssWidth, cssHeight) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.round(cssWidth * dpr));
  canvas.height = Math.max(1, Math.round(cssHeight * dpr));
  canvas.style.width = `${cssWidth}px`;
  canvas.style.height = `${cssHeight}px`;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}
