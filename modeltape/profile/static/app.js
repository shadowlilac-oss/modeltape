/* ModelTape Profiler SPA Controller: Run/Step/Tool navigation & TensorBoard reload hook */

import { escHtml, hideTooltip } from './views/format.js';
import { renderOverview } from './views/overview.js';
import { renderPrecisionHw } from './views/precision_hw.js';
import { renderOpProfile } from './views/op_profile.js';
import { renderRoofline } from './views/roofline.js';
import { renderTraceViewer } from './views/trace_viewer.js';
import { renderMemoryViewer } from './views/memory_viewer.js';
import { renderGraphViewer } from './views/graph_viewer.js';
import { renderInputPipeline } from './views/input_pipeline.js';

const TOOL_ENDPOINTS = {
  overview: 'api/overview',
  precision_hw: 'api/precision_hw',
  op_profile: 'api/op_profile',
  roofline: 'api/roofline',
  trace: 'api/trace',
  memory: 'api/memory',
  graph: 'api/graph',
  input_pipeline: 'api/input_pipeline',
};

const state = {
  runs: [],
  runId: '',
  step: 'all',
  tool: 'overview',
  lastPayload: null,
  sidebarCollapsed: false,
};

const elRun = document.getElementById('select-run');
const elStep = document.getElementById('select-step');
const elMeta = document.getElementById('sidebar-meta');
const elMain = document.getElementById('main-view');
const elSidebar = document.getElementById('sidebar');
const elThemeBtn = document.getElementById('btn-theme');
const elThemeIcon = document.getElementById('theme-icon');

function parseUrlParams() {
  const sp = new URLSearchParams(window.location.search);
  const t = sp.get('tool');
  if (t && TOOL_ENDPOINTS[t]) state.tool = t;
  const r = sp.get('run');
  if (r) state.runId = r;
  const s = sp.get('step');
  if (s) state.step = s;
  const th = sp.get('theme');
  if (th === 'dark' || th === 'light') {
    document.documentElement.setAttribute('data-theme', th);
  }
}

function updateThemeButton() {
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  elThemeBtn.title = dark ? 'Switch to light theme' : 'Switch to dark theme';
  elThemeIcon.innerHTML = dark
    ? `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/></svg>`
    : `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>`;
}

function syncNavUI() {
  document.querySelectorAll('.nav-item[data-tool]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tool === state.tool);
  });
}

function populateStepSelector(runMeta) {
  const steps = runMeta?.steps || [];
  let html = `<option value="all">Avg (${steps.length} step${steps.length === 1 ? '' : 's'})</option>`;
  steps.forEach((s) => {
    html += `<option value="${s}">Step ${s}</option>`;
  });
  elStep.innerHTML = html;
  if (state.step !== 'all' && !steps.map(String).includes(String(state.step))) {
    state.step = 'all';
  }
  elStep.value = state.step;
}

function updateSidebarMeta(runMeta) {
  if (!elMeta) return;
  if (!runMeta) {
    elMeta.textContent = '';
    return;
  }
  const modeLabel =
    runMeta.mode === 'live_cuevent' ? 'cuEvent'
    : runMeta.mode === 'recorded' ? 'recorded'
    : 'static';
  elMeta.textContent = `${runMeta.model_name || ''} · ${modeLabel}`;
}

async function fetchJson(url) {
  const resp = await fetch(url, { cache: 'no-store' });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
  return resp.json();
}

async function loadRuns() {
  try {
    const res = await fetchJson('api/runs');
    state.runs = res.runs || [];
  } catch (err) {
    elMain.innerHTML = `<div class="empty-state"><h3>Unable to reach ModelTape XProf API</h3><p>${escHtml(err.message)}</p></div>`;
    return false;
  }

  if (!state.runs.length) {
    elRun.innerHTML = `<option value="">No runs</option>`;
    elStep.innerHTML = `<option value="all">-</option>`;
    elMeta.textContent = '';
    elMain.innerHTML = `<div class="empty-state"><h3>No profile runs in logdir</h3></div>`;
    return false;
  }

  elRun.innerHTML = state.runs
    .map((r) => `<option value="${escHtml(r.id)}">${escHtml(r.run_name)}</option>`)
    .join('');

  if (!state.runId || !state.runs.some((r) => r.id === state.runId)) {
    state.runId = state.runs[0].id;
  }
  elRun.value = state.runId;
  const activeMeta = state.runs.find((r) => r.id === state.runId);
  populateStepSelector(activeMeta);
  updateSidebarMeta(activeMeta);
  return true;
}

function renderActivePayload() {
  hideTooltip();
  if (!state.lastPayload) return;
  const hooks = {
    onSelectTool: (tool) => {
      state.tool = tool;
      syncNavUI();
      loadCurrentView();
    },
    onSelectStep: (stepVal) => {
      state.step = stepVal;
      elStep.value = stepVal;
      loadCurrentView();
    },
  };

  switch (state.tool) {
    case 'overview':
      renderOverview(elMain, state.lastPayload, hooks);
      break;
    case 'precision_hw':
      renderPrecisionHw(elMain, state.lastPayload);
      break;
    case 'op_profile':
      renderOpProfile(elMain, state.lastPayload);
      break;
    case 'roofline':
      renderRoofline(elMain, state.lastPayload);
      break;
    case 'trace':
      renderTraceViewer(elMain, state.lastPayload);
      break;
    case 'memory':
      renderMemoryViewer(elMain, state.lastPayload);
      break;
    case 'graph':
      renderGraphViewer(elMain, state.lastPayload);
      break;
    case 'input_pipeline':
      renderInputPipeline(elMain, state.lastPayload);
      break;
    default:
      renderOverview(elMain, state.lastPayload, hooks);
  }
}

async function loadCurrentView() {
  if (!state.runId) return;
  const ep = TOOL_ENDPOINTS[state.tool] || 'api/overview';
  const qs = new URLSearchParams({ run: state.runId, step: state.step });
  try {
    state.lastPayload = await fetchJson(`${ep}?${qs.toString()}`);
    renderActivePayload();
  } catch (err) {
    elMain.innerHTML = `<div class="empty-state"><h3>Failed to load view</h3><p>${escHtml(err.message)}</p></div>`;
  }
}

document.getElementById('btn-toggle-sidebar').addEventListener('click', () => {
  state.sidebarCollapsed = !state.sidebarCollapsed;
  elSidebar.classList.toggle('collapsed', state.sidebarCollapsed);
  setTimeout(renderActivePayload, 140);
});

elRun.addEventListener('change', () => {
  state.runId = elRun.value;
  state.step = 'all';
  const meta = state.runs.find((r) => r.id === state.runId);
  populateStepSelector(meta);
  updateSidebarMeta(meta);
  loadCurrentView();
});

elStep.addEventListener('change', () => {
  state.step = elStep.value;
  loadCurrentView();
});

document.querySelectorAll('.nav-item[data-tool]').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.tool = btn.dataset.tool;
    syncNavUI();
    loadCurrentView();
  });
});

document.getElementById('btn-refresh').addEventListener('click', async () => {
  if (await loadRuns()) await loadCurrentView();
});

elThemeBtn.addEventListener('click', () => {
  const cur = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
  const next = cur === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  try {
    localStorage.setItem('modeltape_xprof_theme', next);
  } catch {}
  updateThemeButton();
  renderActivePayload();
});

window.addEventListener('resize', () => {
  clearTimeout(window.__mtResizeTimer);
  window.__mtResizeTimer = setTimeout(renderActivePayload, 120);
});

document.addEventListener('tensorboard-reload', async () => {
  if (await loadRuns()) await loadCurrentView();
});

parseUrlParams();
updateThemeButton();
syncNavUI();
loadRuns().then((ok) => {
  if (ok) loadCurrentView();
});
