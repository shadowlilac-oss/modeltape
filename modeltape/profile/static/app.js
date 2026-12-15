/* ModelTape XProf SPA Controller — Navigation, API Data Fetching, Theme & TensorBoard Iframe Sync */

import { escHtml, fmtNum, hideTooltip, spillBadgeHtml } from './views/format.js';
import { renderOverview } from './views/overview.js';
import { renderOpProfile } from './views/op_profile.js';
import { renderRoofline } from './views/roofline.js';
import { renderTraceViewer } from './views/trace_viewer.js';
import { renderMemoryViewer } from './views/memory_viewer.js';
import { renderGraphViewer } from './views/graph_viewer.js';
import { renderInputPipeline } from './views/input_pipeline.js';

const TOOL_ENDPOINTS = {
  overview: 'api/overview',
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
  lastOverview: null,
  lastPayload: null,
  sidebarCollapsed: false,
};

const elRun = document.getElementById('select-run');
const elStep = document.getElementById('select-step');
const elTool = document.getElementById('select-tool');
const elMode = document.getElementById('badge-mode');
const elMain = document.getElementById('main-view');
const elSidebar = document.getElementById('sidebar');
const elSideSummary = document.getElementById('sidebar-summary');
const elThemeBtn = document.getElementById('btn-theme');
const elThemeIcon = document.getElementById('theme-icon');
const elThemeLabel = document.getElementById('theme-label');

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
  elThemeLabel.textContent = dark ? 'Light' : 'Dark';
  elThemeIcon.innerHTML = dark
    ? `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/></svg>`
    : `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>`;
}

function syncNavUI() {
  elTool.value = state.tool;
  document.querySelectorAll('.nav-item[data-tool]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tool === state.tool);
  });
}

function populateStepSelector(runMeta) {
  const steps = runMeta?.steps || [];
  let html = `<option value="all">Average (${steps.length} step${steps.length === 1 ? '' : 's'})</option>`;
  steps.forEach((s) => {
    html += `<option value="${s}">Step ${s}</option>`;
  });
  elStep.innerHTML = html;
  if (state.step !== 'all' && !steps.map(String).includes(String(state.step))) {
    state.step = 'all';
  }
  elStep.value = state.step;
}

function updateSidebarSummary(runMeta) {
  if (!runMeta) {
    elSideSummary.innerHTML = '';
    return;
  }
  const modeLabel =
    runMeta.mode === 'live_cuevent' ? 'Live cuEvent'
    : runMeta.mode === 'recorded' ? 'Recorded'
    : 'Static Est.';
  elMode.textContent = modeLabel;
  elMode.classList.toggle('live', runMeta.mode === 'live_cuevent');

  elSideSummary.innerHTML = `
    <div class="sum-title">${escHtml(runMeta.model_name)}</div>
    <div class="sum-row"><span>MFU</span><strong class="mono">${Number(runMeta.mfu_pct || 0).toFixed(1)}%</strong></div>
    <div class="sum-row"><span>Goodput</span><strong class="mono">${Number(runMeta.goodput_pct || 0).toFixed(1)}%</strong></div>
    <div class="sum-row"><span>Steps</span><strong class="mono">${runMeta.num_steps || 1}</strong></div>
    <div class="sum-row"><span>Gate</span><span>${spillBadgeHtml(runMeta.max_spill_bytes || 0)}</span></div>
  `;
}

async function fetchJson(url) {
  const resp = await fetch(url, { cache: 'no-store' });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ${url}`);
  }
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
    elRun.innerHTML = `<option value="">No runs found</option>`;
    elStep.innerHTML = `<option value="all">—</option>`;
    elMain.innerHTML = `
      <div class="empty-state">
        <h3>No ModelTape profile runs found in logdir</h3>
        <p>Run <code class="mono">with model.profile("./runs/exp1") as prof:</code> or <code class="mono">model.export_graph_profile("./runs/exp1")</code>.</p>
      </div>`;
    return false;
  }

  elRun.innerHTML = state.runs
    .map((r) => `<option value="${escHtml(r.id)}">${escHtml(r.run_name)} (${escHtml(r.model_name)})</option>`)
    .join('');

  if (!state.runId || !state.runs.some((r) => r.id === state.runId)) {
    state.runId = state.runs[0].id;
  }
  elRun.value = state.runId;
  const activeMeta = state.runs.find((r) => r.id === state.runId);
  populateStepSelector(activeMeta);
  updateSidebarSummary(activeMeta);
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

// Wire controls
document.getElementById('btn-toggle-sidebar').addEventListener('click', () => {
  state.sidebarCollapsed = !state.sidebarCollapsed;
  elSidebar.classList.toggle('collapsed', state.sidebarCollapsed);
  setTimeout(renderActivePayload, 160);
});

elRun.addEventListener('change', () => {
  state.runId = elRun.value;
  state.step = 'all';
  const meta = state.runs.find((r) => r.id === state.runId);
  populateStepSelector(meta);
  updateSidebarSummary(meta);
  loadCurrentView();
});

elStep.addEventListener('change', () => {
  state.step = elStep.value;
  loadCurrentView();
});

elTool.addEventListener('change', () => {
  state.tool = elTool.value;
  syncNavUI();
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

// TensorBoard iframe reload hook (exact openxla/xprof convention)
document.addEventListener('tensorboard-reload', async () => {
  if (await loadRuns()) await loadCurrentView();
});

// Boot
parseUrlParams();
updateThemeButton();
syncNavUI();
loadRuns().then((ok) => {
  if (ok) loadCurrentView();
});
