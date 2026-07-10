/**
 * app.js — CFD Pressure Prediction Dashboard — Main Controller
 * Manages state, API calls, Chart.js rendering, and UI updates.
 */

'use strict';

// ── Configuration ────────────────────────────────────────────
const API_BASE = window.location.origin;   // same host as the Flask server

// ── State ─────────────────────────────────────────────────────
const state = {
  ports:      [],          // all 43 points from /api/ports
  filtered:   [],          // currently visible in list
  filter:     'all',
  selectedId: 'P7',
  lastResult: null,
  chartInstance: null,
  showSteadyLine: true,
};

// ── DOM refs ──────────────────────────────────────────────────
const $ = id => document.getElementById(id);

// ── Train value badges ────────────────────────────────────────────
const VELOCITY_TRAIN = [20, 25, 30, 35, 40, 45, 50];
const AOA_TRAIN      = [-5, 0, 5, 10, 15, 20];

// ── Init ─────────────────────────────────────────────────────
async function init() {
  console.log('[APP] init start');
  buildTrainBadges();
  bindSliders();
  await fetchPorts();
  await fetchModelInfo();
  checkHealth();
  AIRFOIL.drawProfile();
  renderAirfoil();
  console.log('[APP] init done');
}

document.addEventListener('DOMContentLoaded', init);

function buildTrainBadges() {
  const vDiv = $('velocity-train-badges');
  const aDiv = $('aoa-train-badges');

  VELOCITY_TRAIN.forEach(v => {
    const b = document.createElement('span');
    b.className = 'train-badge'; b.textContent = v; b.id = `vbadge-${v}`;
    vDiv.appendChild(b);
  });
  AOA_TRAIN.forEach(a => {
    const b = document.createElement('span');
    b.className = 'train-badge'; b.textContent = a < 0 ? a : `+${a}`; b.id = `abadge-${a}`;
    aDiv.appendChild(b);
  });
  updateBadges();
}

function updateBadges() {
  const v = parseInt($('velocity-slider').value);
  const a = parseInt($('aoa-slider').value);
  VELOCITY_TRAIN.forEach(t => {
    $(`vbadge-${t}`).classList.toggle('active', t === v);
  });
  AOA_TRAIN.forEach(t => {
    $(`abadge-${t}`).classList.toggle('active', t === a);
  });
}

// ── Sliders ───────────────────────────────────────────────────
function bindSliders() {
  const vSlider = $('velocity-slider');
  const aSlider = $('aoa-slider');

  vSlider.addEventListener('input', () => {
    $('velocity-display').textContent = `${vSlider.value} m/s`;
    updateBadges();
  });
  aSlider.addEventListener('input', () => {
    $('aoa-display').textContent = `${aSlider.value}°`;
    updateBadges();
  });
}

// ── Fetch ports from API ──────────────────────────────────────
async function fetchPorts() {
  try {
    const res = await fetch(`${API_BASE}/api/ports`);
    const data = await res.json();
    state.ports = data.points;
    state.filtered = state.ports;
    renderPortList();
    renderAirfoil();
    selectPort(state.ports.find(p => p.id === state.selectedId) || state.ports[6]);
  } catch (e) {
    console.error('Failed to load ports:', e);
  }
}

// ── Port list rendering ───────────────────────────────────────
window.filterPoints = function(f) {
  state.filter = f;
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  $(`filter-${f}`).classList.add('active');
  if (f === 'all')      state.filtered = state.ports;
  else if (f === 'original') state.filtered = state.ports.filter(p => !p.is_interpolated);
  else                       state.filtered = state.ports.filter(p =>  p.is_interpolated);
  renderPortList();
};

function renderPortList() {
  const list = $('point-list');
  list.innerHTML = '';
  state.filtered.forEach(pt => {
    const item = document.createElement('div');
    item.className = 'point-item' + (pt.id === state.selectedId ? ' selected' : '');
    item.id = `pitem-${pt.id}`;

    const dotCls = pt.id === state.selectedId ? 'selected-dot' : pt.is_interpolated ? 'mid' : '';
    const meta = `x/c=${pt.x_c.toFixed(3)} · ${pt.surface}`;

    item.innerHTML = `
      <span class="point-dot ${dotCls}"></span>
      <span class="point-item-label">${pt.label}</span>
      <span class="point-item-meta">${meta}</span>
    `;
    item.addEventListener('click', () => selectPort(pt));
    list.appendChild(item);
  });
}

function selectPort(pt) {
  state.selectedId = pt.id;
  $('point-display').textContent = pt.label;
  updateLocationInfo(pt);
  renderPortList();
  renderAirfoil();
  showTooltip(pt);
  $('predict-hint').textContent = `Ready — click Predict to run`;
}

function updateLocationInfo(pt) {
  $('loc-id').textContent   = pt.label;
  $('loc-xc').textContent   = pt.x_c.toFixed(4);
  $('loc-ymm').textContent  = pt.y_mm.toFixed(4) + ' mm';
  $('loc-surf').textContent = pt.surface + (pt.surface_flag === 0 ? ' (flag=0)' : ' (flag=1)');
  $('loc-type').textContent = pt.is_interpolated ? '⚠ Interpolated midpoint' : 'Original CFD port';
}

// ── Airfoil SVG ───────────────────────────────────────────────
function renderAirfoil() {
  AIRFOIL.drawPorts(
    state.ports,
    state.selectedId,
    (pt) => { if (pt) showTooltip(pt); else hideTooltip(); },
    (pt) => selectPort(pt)
  );
}

function showTooltip(pt) {
  if (!pt) return;
  $('tt-title').textContent = pt.label;
  $('tt-xc').textContent    = pt.x_c.toFixed(4);
  $('tt-ymm').textContent   = pt.y_mm.toFixed(4) + ' mm';
  $('tt-surf').textContent  = `${pt.surface} (flag=${pt.surface_flag})`;
  const interp = $('tt-interp-row');
  pt.is_interpolated ? interp.classList.remove('hidden') : interp.classList.add('hidden');
  $('port-tooltip').classList.remove('hidden');
}

function hideTooltip() {
  $('port-tooltip').classList.add('hidden');
}

// ── Health check ──────────────────────────────────────────────
async function checkHealth() {
  try {
    const res  = await fetch(`${API_BASE}/api/health`);
    const data = await res.json();
    const pill = $('status-pill');
    const txt  = $('status-text');
    if (data.pipeline_ready) {
      pill.className = 'status-pill ok';
      txt.textContent = 'Models Ready';
    } else {
      pill.className = 'status-pill warn';
      txt.textContent = 'Models not loaded';
    }
  } catch (e) {
    const pill = $('status-pill');
    pill.className = 'status-pill err';
    $('status-text').textContent = 'Server offline';
  }
}

// ── Model info ────────────────────────────────────────────────
async function fetchModelInfo() {
  try {
    const res = await fetch(`${API_BASE}/api/model-info`);
    const data = await res.json();
    renderModelLayers('model-layers-steady', data.steady_model.layers);
    renderModelLayers('model-layers-fourier', data.fourier_model.layers);
  } catch (e) {
    $('model-layers-steady').textContent  = 'Error loading model info';
    $('model-layers-fourier').textContent = 'Error loading model info';
  }
}

function renderModelLayers(elId, layers) {
  const el = $(elId);
  el.innerHTML = layers.map(l => {
    if (l.type === 'Input') {
      return `<div class="layer-row"><span class="layer-type">Input</span><span class="layer-units">${l.shape[0]}</span></div>`;
    }
    return `<div class="layer-row">
      <span class="layer-type">${l.type}</span>
      <span class="layer-act">${l.activation || ''}</span>
      <span class="layer-units">${l.units || '?'}</span>
    </div>`;
  }).join('');
}

// ── Prediction ────────────────────────────────────────────────
window.runPrediction = async function() {
  const velocity = parseFloat($('velocity-slider').value);
  const aoa      = parseFloat($('aoa-slider').value);
  const pointId  = state.selectedId;

  if (!pointId) {
    alert('Please select a pressure port first.');
    return;
  }

  showLoading('Running prediction pipeline…');

  try {
    const res = await fetch(`${API_BASE}/api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ velocity, aoa, point_id: pointId }),
    });

    const data = await res.json();

    if (!res.ok) {
      hideLoading();
      const pill = $('status-pill');
      pill.className = 'status-pill err';
      $('status-text').textContent = data.error || 'Prediction failed';
      $('predict-hint').textContent = `⚠ ${data.error || 'Prediction failed'}`;
      return;
    }

    state.lastResult = data;
    updateResults(data);
    renderChart(data);
    renderAirfoil(); // re-render to keep selection highlighted

    const pill = $('status-pill');
    pill.className = 'status-pill ok';
    $('status-text').textContent = 'Models Ready';
    $('predict-hint').textContent = `✓ Predicted in ${velocity} m/s, α=${aoa}°`;

  } catch (e) {
    $('predict-hint').textContent = `⚠ Error: ${e.message}`;
  } finally {
    hideLoading();
  }
};

function updateResults(data) {
  const fmt1 = v => v != null ? v.toFixed(1) : '—';
  const fmt3 = v => v != null ? v.toFixed(3) : '—';

  animateValue('val-q-steady', fmt1(data.q_steady));
  animateValue('val-peak',     fmt1(data.stats.peak));
  animateValue('val-min',      fmt1(data.stats.minimum));
  animateValue('val-mean',     fmt1(data.stats.mean));
  animateValue('val-range',    fmt1(data.stats.pressure_range));
  animateValue('val-t-peak',   fmt3(data.stats.time_of_peak));
  animateValue('val-t-min',    fmt3(data.stats.time_of_min));
}

function animateValue(id, value) {
  const el = $(id);
  el.textContent = value;
  el.classList.remove('value-updated');
  void el.offsetWidth; // force reflow
  el.classList.add('value-updated');
}

// ── Chart.js ──────────────────────────────────────────────────
let pressureChart = null;

function renderChart(data) {
  const times   = data.time;
  const qlocal  = data.q_local;
  const qsteady = data.q_steady;

  $('chart-placeholder').classList.add('hidden');

  const ctx = $('pressure-chart').getContext('2d');

  // Gradient fill
  const grad = ctx.createLinearGradient(0, 0, 0, ctx.canvas.height);
  grad.addColorStop(0,   'rgba(108,159,255,0.35)');
  grad.addColorStop(0.5, 'rgba(108,159,255,0.08)');
  grad.addColorStop(1,   'rgba(108,159,255,0)');

  const datasets = [
    {
      label:           'q_local_Pa (predicted)',
      data:            qlocal,
      borderColor:     '#6c9fff',
      backgroundColor: grad,
      borderWidth:     2,
      fill:            true,
      tension:         0.35,
      pointRadius:     0,
      pointHoverRadius: 5,
      pointHoverBackgroundColor: '#6c9fff',
    }
  ];

  if (state.showSteadyLine) {
    datasets.push({
      label:        'q_steady (Step 1)',
      data:         times.map(() => qsteady),
      borderColor:  '#fb923c',
      borderWidth:  1.5,
      borderDash:   [6, 4],
      fill:         false,
      tension:      0,
      pointRadius:  0,
    });
  }

  if (pressureChart) {
    pressureChart.destroy();
  }

  pressureChart = new Chart(ctx, {
    type: 'line',
    data: { labels: times, datasets },
    options: {
      responsive:          true,
      maintainAspectRatio: false,
      animation:           { duration: 500, easing: 'easeOutQuart' },
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: {
          labels: {
            color: '#7a8fad', font: { family: 'Inter', size: 11 },
            boxWidth: 20, padding: 16,
          },
        },
        tooltip: {
          backgroundColor: '#1a2235',
          borderColor:     '#2a3d5a',
          borderWidth:     1,
          titleColor:      '#e2e8f4',
          bodyColor:       '#7a8fad',
          titleFont:       { family: 'JetBrains Mono', size: 11 },
          bodyFont:        { family: 'Inter', size: 11 },
          callbacks: {
            title: items => `t = ${parseFloat(items[0].label).toFixed(2)} s`,
            label: item  => ` ${item.dataset.label}: ${item.parsed.y.toFixed(2)} Pa`,
          },
        },
        zoom: {
          pan:  { enabled: true, mode: 'x' },
          zoom: { wheel: { enabled: true }, pinch: { enabled: true }, mode: 'x' },
        },
      },
      scales: {
        x: {
          type:  'linear',
          title: { display: true, text: 'Time (s)', color: '#4a5e7a', font: { size: 11 } },
          ticks: {
            color:     '#4a5e7a',
            maxTicksLimit: 10,
            callback: v => `${v.toFixed(2)}s`,
          },
          grid:  { color: '#1a2d44' },
        },
        y: {
          title: { display: true, text: 'Dynamic Pressure (Pa)', color: '#4a5e7a', font: { size: 11 } },
          ticks: { color: '#4a5e7a', maxTicksLimit: 8 },
          grid:  { color: '#1a2d44' },
        },
      },
    },
  });

  state.chartInstance = pressureChart;
}

// ── Chart controls ────────────────────────────────────────────
window.resetZoom = function() {
  if (pressureChart) pressureChart.resetZoom();
};

window.toggleSteadyLine = function() {
  state.showSteadyLine = !state.showSteadyLine;
  const btn = $('steady-toggle-btn');
  btn.style.opacity = state.showSteadyLine ? '1' : '0.4';
  if (state.lastResult) renderChart(state.lastResult);
};

// ── Loading overlay ───────────────────────────────────────────
function showLoading(msg) {
  $('loading-text').textContent = msg || 'Loading…';
  $('loading-overlay').classList.remove('hidden');
  $('predict-btn').disabled = true;
}

function hideLoading() {
  $('loading-overlay').classList.add('hidden');
  $('predict-btn').disabled = false;
}
