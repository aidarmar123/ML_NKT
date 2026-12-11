/** Dashboard rendering, ML file upload, detailed analytics, and export. */

import { apiFetch } from './api.js';
import { getCurrentUser } from './auth.js';
import {
  renderProbabilityHistogram,
  renderRateIntervalChart,
  renderRiskMatrixScatter,
  renderRunsTrendChart,
  renderShapChart,
  renderTopRiskWellsChart,
} from './charts.js';

const $ = id => document.getElementById(id);

const RISK_THRESHOLDS = {
  medium: 0.26,
  high: 0.3824,
  critical: 0.5205,
};

const RECOMMENDATIONS = {
  critical: 'Первоочередная проверка / срочный вывод в ремонт (риск ≥ 52,05%)',
  red: 'Внеочередная проверка (ЭМДС / дефектоскопия) и план ППР',
  yellow: 'Усиленное наблюдение и ингибиторная защита',
  green: 'Штатный контроль',
  unknown: 'Недостаточно данных для оценки',
};

const COF_LABELS = {
  high: 'Высокий',
  medium: 'Средний',
  low: 'Низкий',
};

const PHYSICS_STATUS_LABELS = {
  full: 'полный расчёт',
  partial: 'частичные данные',
  minimal: 'базовый расчёт',
  active: 'активен',
};

export const state = {
  rows: [],
  fileName: '',
  uploadedBy: '',
  hasRegression: false,
  elapsedMs: null,
  threshold: null,
  redThreshold: null,
  modelMetrics: { classification: {}, regression: {} },
  liveMetrics: null,
  server: {
    online: false,
    modelLoaded: false,
    regModelLoaded: false,
    threshold: null,
    redThreshold: null,
    error: '',
  },
  sort: { key: 'rank', dir: 'asc' },
  selectedField: 'all',
  top20Only: false,
  fieldOptions: [],
  acActiveIndex: -1,
  page: 1,
  pageSize: 50,
};

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#039;',
  }[ch]));
}

function toNumber(value) {
  if (value === null || value === undefined || value === '') return null;
  const n = Number(String(value).replace(/\s/g, '').replace(',', '.'));
  return Number.isFinite(n) ? n : null;
}

export function setLoading(open, title = 'Идёт расчёт моделью...') {
  $('loadingTitle').textContent = title;
  $('loadingOverlay').classList.toggle('open', open);
}

export function showValidationBanner(type, message) {
  const el = $('validationBanner');
  if (!el) return;
  if (!message) {
    el.hidden = true;
    el.className = 'validation-banner';
    $('validationContent').textContent = '';
    return;
  }
  el.className = `validation-banner ${type === 'error' ? 'is-error' : 'is-warn'}`;
  $('validationContent').textContent = message;
  el.hidden = false;
}

function classifyByProb(prob, riskOverrideApplied = false) {
  if (riskOverrideApplied) return 'critical';
  if (prob === null || prob === undefined) return 'unknown';
  if (prob >= RISK_THRESHOLDS.critical) return 'critical';
  if (prob >= RISK_THRESHOLDS.high) return 'red';
  if (prob >= RISK_THRESHOLDS.medium) return 'yellow';
  return 'green';
}

function normalizeZone(rawZone, predLabel, prob, threshold, riskOverrideApplied = false) {
  if (riskOverrideApplied) return 'critical';
  if (prob !== null && prob !== undefined) {
    return classifyByProb(prob, riskOverrideApplied);
  }
  if (rawZone !== undefined && rawZone !== null && String(rawZone).trim() !== '') {
    const z = String(rawZone).toLowerCase().trim();
    if (z.includes('crit') || z.includes('крит') || z.includes('purple')) return 'critical';
    if (z.includes('red') || z.includes('красн')) return 'red';
    if (z.includes('yellow') || z.includes('жёлт') || z.includes('желт')) return 'yellow';
    if (z.includes('green') || z.includes('зел')) return 'green';
  }
  const thr = threshold !== null ? threshold : 0.5;
  if (predLabel === 1) return 'red';
  if (predLabel === 0) return 'green';
  return 'unknown';
}

function normalizePrediction(record) {
  const well = record['Cкважина'] ?? record['Скважина'] ?? record.well;
  if (well === undefined || well === null || String(well).trim() === '') return null;

  let mlProb = toNumber(record.prob_corrosion_ml ?? record.prob_corrosion);
  if (mlProb !== null && mlProb > 1) mlProb /= 100;
  if (mlProb !== null) mlProb = Math.max(0, Math.min(1, mlProb));

  let adjustedPof = toNumber(record.adjusted_pof_score);
  if (adjustedPof !== null && adjustedPof > 1) adjustedPof /= 100;
  if (adjustedPof !== null) adjustedPof = Math.max(0, Math.min(1, adjustedPof));

  const hasPhysics = Boolean(record.failure_risk_zone || record.physics_status || adjustedPof !== null);
  const prob = hasPhysics && adjustedPof !== null ? adjustedPof : mlProb;

  const predLabel = toNumber(record.pred_label);
  const threshold = toNumber(record.threshold);
  const redThreshold = toNumber(record.red_threshold);
  const rank = toNumber(record.risk_rank);
  // Physical RBI fields (src/physics.py)
  const physicsDeltaLogit = toNumber(record.physics_delta_logit);
  const cofLevel = record.cof_level ? String(record.cof_level).trim().toLowerCase() : '';
  const cofScore = toNumber(record.cof_score);
  const cofDrivers = Array.isArray(record.cof_drivers)
    ? record.cof_drivers
    : (record.cof_drivers ? String(record.cof_drivers).split(';').map(s => s.trim()).filter(Boolean) : []);
  const riskOverrideApplied = Boolean(record.risk_override_applied);

  const mlZone = normalizeZone(record.ml_risk_zone || record.risk_zone, predLabel, mlProb, threshold, false);
  const zone = normalizeZone(record.failure_risk_zone || record.risk_zone, predLabel, prob, threshold, riskOverrideApplied);
  const explanation = String(record.top_features_explanation ?? '').trim();
  const topFactors = Array.isArray(record.top_factors) ? record.top_factors : [];
  const recommendation = String(
    record.engineering_recommendation || RECOMMENDATIONS[zone] || record.recommendation || ''
  ).trim();
  const overrideReason = record.override_reason ? String(record.override_reason).trim() : '';
  const feco3ProtectionApplied = Boolean(record.feco3_protection_applied);
  const physicsStatus = record.physics_status ? String(record.physics_status).trim().toLowerCase() : '';
  const dataQualityWarnings = Array.isArray(record.data_quality_warnings)
    ? record.data_quality_warnings
    : (record.data_quality_warnings ? String(record.data_quality_warnings).split(';').map(s => s.trim()).filter(Boolean) : []);
  const triggeredMechanisms = Array.isArray(record.triggered_mechanisms)
    ? record.triggered_mechanisms
    : (record.triggered_mechanisms
      ? String(record.triggered_mechanisms).split(';').map(s => s.trim()).filter(Boolean).map(code => ({ code, priority: '', summary_ru: code }))
      : []);

  const predRate = toNumber(record.pred_rate_mm_yr);
  const predP10 = toNumber(record.pred_p10_mm_yr);
  const predP90 = toNumber(record.pred_p90_mm_yr);
  const predictionRegime = record.prediction_regime ? String(record.prediction_regime).trim() : '';
  const rateExplanation = String(record.rate_explanation ?? '').trim();

  return {
    well: String(well).trim(),
    prob,
    mlProb,
    adjustedPof,
    hasPhysics,
    predLabel,
    threshold,
    redThreshold,
    rank,
    zone,
    mlZone,
    explanation,
    topFactors,
    recommendation,
    physicsDeltaLogit,
    cofLevel,
    cofScore,
    cofDrivers,
    riskOverrideApplied,
    overrideReason,
    feco3ProtectionApplied,
    physicsStatus,
    dataQualityWarnings,
    triggeredMechanisms,
    predRate,
    predP10,
    predP90,
    predictionRegime,
    rateExplanation,
  };
}

function getRowMetrics(row) {
  const p = row.prediction;
  const isRatePredicted = Boolean(p && p.predRate !== null);
  const displayRate = isRatePredicted ? p.predRate : null;
  const pct = p && p.prob !== null ? Math.round(p.prob * 1000) / 10 : null;
  const mlRiskPct = p && p.mlProb !== null ? Math.round(p.mlProb * 1000) / 10 : null;
  const zone = p ? p.zone : 'unknown';

  const zoneMap = {
    critical: { label: 'Критический', pill: 'pill-purple', riskClass: 'risk-purple', fill: 'fill-purple', order: 0 },
    red: { label: 'Высокий риск', pill: 'pill-red', riskClass: 'risk-red', fill: 'fill-red', order: 1 },
    yellow: { label: 'Средний риск', pill: 'pill-yellow', riskClass: 'risk-yellow', fill: 'fill-yellow', order: 2 },
    green: { label: 'Низкий риск', pill: 'pill-green', riskClass: 'risk-green', fill: 'fill-green', order: 3 },
    unknown: { label: 'Нет оценки', pill: 'pill-muted', riskClass: '', fill: '', order: 4 },
  };
  const z = zoneMap[zone] || zoneMap.unknown;

  return {
    riskPct: pct,
    mlRiskPct,
    hasPhysics: Boolean(p && p.hasPhysics),
    mlZone: p ? p.mlZone : 'unknown',
    physicsDeltaLogit: p ? p.physicsDeltaLogit : null,
    cofLevel: p ? p.cofLevel : '',
    cofScore: p ? p.cofScore : null,
    cofDrivers: p ? (p.cofDrivers || []) : [],
    riskOverrideApplied: Boolean(p && p.riskOverrideApplied),
    overrideReason: p ? p.overrideReason : '',
    feco3ProtectionApplied: Boolean(p && p.feco3ProtectionApplied),
    physicsStatus: p ? p.physicsStatus : '',
    dataQualityWarnings: p ? (p.dataQualityWarnings || []) : [],
    triggeredMechanisms: p ? (p.triggeredMechanisms || []) : [],
    zone,
    statusLabel: z.label,
    pillClass: z.pill,
    riskClass: z.riskClass,
    fillClass: z.fill,
    zoneOrder: z.order,
    rank: p ? p.rank : null,
    explanation: p ? p.explanation : '',
    topFactors: p ? (p.topFactors || []) : [],
    recommendation: (p && p.recommendation) || RECOMMENDATIONS[zone] || RECOMMENDATIONS.unknown,
    displayRate,
    isRatePredicted,
    predP10: p ? p.predP10 : null,
    predP90: p ? p.predP90 : null,
    predictionRegime: p ? p.predictionRegime : '',
    rateExplanation: p ? p.rateExplanation : '',
  };
}

export function applyRunPayload(payload, fallbackFilename = '') {
  if (!payload || !Array.isArray(payload.predictions)) return;
  state.fileName = payload.filename || fallbackFilename;
  state.uploadedBy = payload.uploaded_by || '';
  state.hasRegression = Boolean(payload.reg_model_loaded);
  state.elapsedMs = payload.elapsed_ms ?? null;
  state.threshold = payload.threshold ?? null;
  state.redThreshold = payload.red_threshold ?? null;
  if (payload.model_metrics) state.modelMetrics = payload.model_metrics;
  state.liveMetrics = payload.live_metrics || null;
  state.page = 1;

  state.rows = payload.predictions.map((rec, idx) => {
    const norm = normalizePrediction(rec);
    return {
      index: idx,
      well: norm ? norm.well : `row_${idx}`,
      field: String(rec.field ?? '—').trim() || '—',
      depth: toNumber(rec.depth),
      dataCompleteness: toNumber(rec.data_completeness),
      prediction: norm,
    };
  });

  if (Array.isArray(payload.warnings) && payload.warnings.length) {
    showValidationBanner('warn', 'Предупреждения валидации:\n• ' + payload.warnings.join('\n• '));
  } else {
    showValidationBanner(null, '');
  }

  populateFieldFilter();
  renderAll();
}

export async function checkServerHealth() {
  try {
    const data = await apiFetch('/health');
    state.server = {
      online: true,
      modelLoaded: Boolean(data.model_loaded),
      regModelLoaded: Boolean(data.reg_model_loaded),
      threshold: data.threshold ?? null,
      redThreshold: data.red_threshold ?? null,
      error: data.error || '',
    };
    if (data.model_metrics) {
      state.modelMetrics = data.model_metrics;
    }
  } catch (err) {
    state.server = {
      online: false,
      modelLoaded: false,
      regModelLoaded: false,
      threshold: null,
      redThreshold: null,
      error: err.message,
    };
  }
  renderStatus();
  renderDevMetrics();
  return state.server;
}

export async function loadLatestRun() {
  try {
    const data = await apiFetch('/api/runs/latest');
    if (data.run) {
      applyRunPayload(data.run);
    }
  } catch {
    // ignore if none
  }
}

export async function loadRunsHistory() {
  const user = getCurrentUser();
  if (!user || !['admin', 'director'].includes(user.role)) return;
  const tbody = $('runsHistoryBody');
  try {
    const data = await apiFetch('/api/runs/history');
    const runs = data.runs || [];
    renderRunsTrendChart($('runsTrendChart'), runs);
    if (!runs.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="empty-cell">История расчётов пока пуста</td></tr>';
      return;
    }
    tbody.innerHTML = runs.map(r => {
      const dt = r.created_at ? new Date(r.created_at).toLocaleString('ru-RU', {
        day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit',
      }) : '—';
      return `
        <tr>
          <td class="mono">${escapeHtml(r.filename)}</td>
          <td>${escapeHtml(r.uploaded_by)}</td>
          <td class="mono">${r.total_wells}</td>
          <td class="mono">
            <span class="risk-red">${r.red_count}</span> /
            <span class="risk-yellow">${r.yellow_count}</span> /
            <span class="risk-green">${r.green_count}</span>
          </td>
          <td class="mono">${dt}</td>
        </tr>
      `;
    }).join('');
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">${escapeHtml(err.message)}</td></tr>`;
  }
}

export async function uploadFile(file) {
  const srv = await checkServerHealth();
  if (!srv.online) {
    throw new Error('Нет связи с локальным сервером FastAPI. Запустите start_demo.bat.');
  }
  if (!srv.modelLoaded) {
    throw new Error(srv.error || 'Модель классификации не загружена (artifacts/model.joblib).');
  }

  const formData = new FormData();
  formData.append('file', file);

  setLoading(true, `Анализ файла ${file.name}...`);
  try {
    const payload = await apiFetch('/predict', {
      method: 'POST',
      body: formData,
    });
    applyRunPayload(payload, file.name);
    await loadRunsHistory();
  } finally {
    setLoading(false);
  }
}

/* ---------- Rendering ---------- */

function highlightMatch(text, query) {
  const safe = escapeHtml(text);
  if (!query) return safe;
  const idx = text.toLowerCase().indexOf(query.toLowerCase());
  if (idx === -1) return safe;
  return (
    escapeHtml(text.slice(0, idx)) +
    `<mark>${escapeHtml(text.slice(idx, idx + query.length))}</mark>` +
    escapeHtml(text.slice(idx + query.length))
  );
}

function populateFieldFilter() {
  const counts = new Map();
  state.rows.forEach(r => {
    const f = r.field;
    if (!f || f === '—') return;
    counts.set(f, (counts.get(f) || 0) + 1);
  });
  state.fieldOptions = [...counts.entries()]
    .sort((a, b) => a[0].localeCompare(b[0], 'ru'))
    .map(([name, count]) => ({ name, count }));

  if (state.selectedField !== 'all' && !counts.has(state.selectedField)) {
    state.selectedField = 'all';
  }
  syncFieldFilterInput();
}

export function syncFieldFilterInput() {
  const input = $('fieldFilterInput');
  const clearBtn = $('fieldFilterClear');
  if (!input) return;
  if (state.selectedField === 'all') {
    input.value = '';
    if (clearBtn) clearBtn.hidden = true;
  } else {
    input.value = state.selectedField;
    if (clearBtn) clearBtn.hidden = false;
  }
}

export function selectFieldFilter(fieldValue) {
  state.selectedField = fieldValue || 'all';
  state.acActiveIndex = -1;
  state.page = 1;
  syncFieldFilterInput();
  closeFieldDropdown();
  renderTable();
}

export function closeFieldDropdown() {
  const dd = $('fieldFilterDropdown');
  if (dd) dd.hidden = true;
  state.acActiveIndex = -1;
}

export function renderFieldDropdown(query = '') {
  const dd = $('fieldFilterDropdown');
  if (!dd) return;
  const q = query.trim().toLowerCase();

  const items = [];
  if (!q || 'все месторождения'.includes(q)) {
    items.push({ value: 'all', label: 'Все месторождения', count: state.rows.length });
  }
  state.fieldOptions.forEach(opt => {
    if (!q || opt.name.toLowerCase().includes(q)) {
      items.push({ value: opt.name, label: opt.name, count: opt.count });
    }
  });

  if (!items.length) {
    dd.innerHTML = '<div class="field-ac-empty">Месторождение не найдено</div>';
    dd.hidden = false;
    return;
  }

  dd.innerHTML = items.map((item, idx) => {
    const isSel = state.selectedField === item.value;
    const isAct = state.acActiveIndex === idx;
    return `
      <div class="field-ac-item ${isSel ? 'is-selected' : ''} ${isAct ? 'is-active' : ''}" data-field-val="${escapeHtml(item.value)}" data-ac-idx="${idx}">
        <span class="field-ac-name">${highlightMatch(item.label, q)}</span>
        <span class="field-ac-count mono">${item.count}</span>
      </div>
    `;
  }).join('');
  dd.hidden = false;
}

export function initFieldAutocomplete() {
  const container = $('fieldAutocomplete');
  const input = $('fieldFilterInput');
  const dd = $('fieldFilterDropdown');
  const clearBtn = $('fieldFilterClear');
  if (!container || !input || !dd) return;

  input.addEventListener('focus', () => {
    renderFieldDropdown(state.selectedField === 'all' ? input.value : '');
  });

  input.addEventListener('input', () => {
    const val = input.value;
    if (clearBtn) clearBtn.hidden = !val.trim();
    if (!val.trim() && state.selectedField !== 'all') {
      state.selectedField = 'all';
      state.page = 1;
      renderTable();
    }
    state.acActiveIndex = -1;
    renderFieldDropdown(val);
  });

  input.addEventListener('keydown', e => {
    const nodes = [...dd.querySelectorAll('.field-ac-item')];
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      if (dd.hidden) renderFieldDropdown(input.value);
      const list = [...dd.querySelectorAll('.field-ac-item')];
      if (!list.length) return;
      state.acActiveIndex = (state.acActiveIndex + 1) % list.length;
      list.forEach((n, i) => n.classList.toggle('is-active', i === state.acActiveIndex));
      list[state.acActiveIndex]?.scrollIntoView({ block: 'nearest' });
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      if (!nodes.length) return;
      state.acActiveIndex = (state.acActiveIndex - 1 + nodes.length) % nodes.length;
      nodes.forEach((n, i) => n.classList.toggle('is-active', i === state.acActiveIndex));
      nodes[state.acActiveIndex]?.scrollIntoView({ block: 'nearest' });
    } else if (e.key === 'Enter') {
      if (!dd.hidden && nodes.length) {
        e.preventDefault();
        const target = nodes[state.acActiveIndex >= 0 ? state.acActiveIndex : 0];
        if (target) selectFieldFilter(target.dataset.fieldVal);
      }
    } else if (e.key === 'Escape') {
      closeFieldDropdown();
      syncFieldFilterInput();
      input.blur();
    }
  });

  dd.addEventListener('mousedown', e => {
    const item = e.target.closest('.field-ac-item');
    if (!item) return;
    e.preventDefault();
    selectFieldFilter(item.dataset.fieldVal);
  });

  if (clearBtn) {
    clearBtn.addEventListener('click', () => {
      selectFieldFilter('all');
      input.focus();
    });
  }

  document.addEventListener('click', e => {
    if (!container.contains(e.target)) {
      closeFieldDropdown();
      syncFieldFilterInput();
    }
  });
}

function renderStatus() {
  const srv = state.server;
  if (srv.online && srv.modelLoaded) {
    $('modelStatusDot').className = 'dot dot-green';
    $('modelStatusTitle').textContent = srv.regModelLoaded
      ? 'Модели: риск + скорость'
      : 'Модель риска активна';
    const thrText = srv.threshold !== null
      ? `Пороги: ${Math.round(srv.threshold * 100)}% / ${Math.round((srv.redThreshold ?? srv.threshold) * 100)}%`
      : 'FastAPI готов.';
    $('modelStatusDesc').textContent = srv.regModelLoaded
      ? `${thrText} · Регрессия подключена.`
      : `${thrText} · Регрессия не загружена.`;
  } else if (srv.online && !srv.modelLoaded) {
    $('modelStatusDot').className = 'dot dot-red';
    $('modelStatusTitle').textContent = 'Модель не загружена';
    $('modelStatusDesc').textContent = srv.error || 'Нет artifacts/model.joblib.';
  } else {
    $('modelStatusDot').className = 'dot dot-red';
    $('modelStatusTitle').textContent = 'Нет связи с сервером';
    $('modelStatusDesc').textContent = 'Запустите start_demo.bat.';
  }

  if ($('modeBadge')) $('modeBadge').textContent = state.hasRegression ? 'ML_NKT: риск + скорость' : 'Модель ML_NKT';
  $('tableNotice').textContent = state.elapsedMs
    ? `Расчёт модели выполнен за ${state.elapsedMs} мс. Кликните по строке для карточки скважины.`
    : 'Кликните по строке для открытия карточки скважины и рекомендаций.';

  const byStr = state.uploadedBy ? ` · загрузил: ${state.uploadedBy}` : '';
  $('fileMeta').textContent = state.fileName
    ? `${state.fileName} · ${state.rows.length} скважин${byStr}`
    : 'Файл данных не загружен';

  $('exportBtn').disabled = state.rows.length === 0;
}

function renderKPIsAndDonut() {
  const total = state.rows.length;
  let critical = 0;
  let red = 0;
  let yellow = 0;
  let green = 0;
  let unknown = 0;
  const rates = [];

  state.rows.forEach(row => {
    const m = getRowMetrics(row);
    if (m.zone === 'critical') critical += 1;
    else if (m.zone === 'red') red += 1;
    else if (m.zone === 'yellow') yellow += 1;
    else if (m.zone === 'green') green += 1;
    else unknown += 1;
    if (m.displayRate !== null) rates.push(m.displayRate);
  });

  const avgRate = rates.length ? (rates.reduce((a, b) => a + b, 0) / rates.length) : null;

  $('kpiTotal').textContent = total || '—';
  $('kpiSourceBadge').textContent = total ? 'Оценено моделью ML' : 'Ожидание файла';
  if ($('kpiCritical')) $('kpiCritical').textContent = total ? critical : '—';
  if ($('kpiCriticalShare')) $('kpiCriticalShare').textContent = total ? `${Math.round((critical / total) * 100)}% от фонда` : 'Нет данных';
  $('kpiHigh').textContent = total ? red : '—';
  $('kpiHighShare').textContent = total ? `${Math.round((red / total) * 100)}% от фонда` : 'Нет данных';
  $('kpiMedium').textContent = total ? yellow : '—';
  $('kpiMediumSub').textContent = total ? `${Math.round((yellow / total) * 100)}% от фонда` : 'Нет данных';
  $('kpiAvgRate').textContent = (state.hasRegression && avgRate !== null) ? avgRate.toFixed(2) : '—';
  $('kpiRateSub').textContent = state.hasRegression ? 'ср. прогноз, мм/год' : 'Модель регрессии не активна';

  $('donutTotal').textContent = total || '—';
  if ($('legCritVal')) $('legCritVal').textContent = total ? critical : '—';
  $('legRedVal').textContent = total ? red : '—';
  $('legYellowVal').textContent = total ? yellow : '—';
  $('legGreenVal').textContent = total ? green : '—';
  $('legUnknownVal').textContent = total ? unknown : '—';

  if (total > 0) {
    const deg0 = (critical / total) * 360;
    const deg1 = deg0 + (red / total) * 360;
    const deg2 = deg1 + (yellow / total) * 360;
    const deg3 = deg2 + (green / total) * 360;
    $('donutChart').style.background = `conic-gradient(
      var(--purple) 0deg ${deg0}deg,
      var(--red) ${deg0}deg ${deg1}deg,
      var(--yellow) ${deg1}deg ${deg2}deg,
      var(--green) ${deg2}deg ${deg3}deg,
      var(--muted-dot) ${deg3}deg 360deg
    )`;
  } else {
    $('donutChart').style.background = 'var(--surface-alt)';
  }
}

function renderFieldBars(containerId, limit) {
  const container = $(containerId);
  if (!container) return;
  const card = container.closest('.card');
  const grid = card ? card.closest('.analytics-grid') : null;

  if (!state.rows.length) {
    if (card) card.hidden = false;
    if (grid) grid.classList.remove('single-col');
    container.innerHTML = '<div class="empty-mini">Нет загруженных данных</div>';
    return;
  }

  const map = new Map();
  state.rows.forEach(row => {
    const f = (row.field || '').trim();
    if (!f || f === '—') return;
    if (!map.has(f)) map.set(f, { field: f, total: 0, critical: 0, red: 0, yellow: 0, green: 0 });
    const item = map.get(f);
    item.total += 1;
    const z = getRowMetrics(row).zone;
    if (z === 'critical') item.critical += 1;
    else if (z === 'red') item.red += 1;
    else if (z === 'yellow') item.yellow += 1;
    else if (z === 'green') item.green += 1;
  });

  // Hide card cleanly when uploaded file has no "Месторождение" column (e.g. classification/test.csv)
  if (map.size === 0) {
    if (card) card.hidden = true;
    if (grid) grid.classList.add('single-col');
    return;
  }

  if (card) card.hidden = false;
  if (grid) grid.classList.remove('single-col');

  const sorted = [...map.values()]
    .sort((a, b) => ((b.critical * 1.5 + b.red + b.yellow * 0.5) / b.total) - ((a.critical * 1.5 + a.red + a.yellow * 0.5) / a.total) || (b.critical + b.red) - (a.critical + a.red))
    .slice(0, limit);

  container.innerHTML = sorted.map(item => {
    const critPct = (item.critical / item.total) * 100;
    const redPct = (item.red / item.total) * 100;
    const yellowPct = (item.yellow / item.total) * 100;
    const greenPct = (item.green / item.total) * 100;
    const hiCount = item.critical + item.red;
    const probPct = Math.round(((hiCount + item.yellow) / item.total) * 100);
    const titleTip = `${item.field}: критический ${item.critical}, высокий ${item.red}, средний ${item.yellow}, низкий ${item.green} (всего ${item.total})`;
    return `
      <div class="bar-row bar-row-detailed" title="${escapeHtml(titleTip)}">
        <span class="bar-label">${escapeHtml(item.field)}</span>
        <div class="bar-track bar-track-stacked">
          ${critPct > 0 ? `<div class="bar-seg seg-purple" style="width:${critPct.toFixed(1)}%"></div>` : ''}
          ${redPct > 0 ? `<div class="bar-seg seg-red" style="width:${redPct.toFixed(1)}%"></div>` : ''}
          ${yellowPct > 0 ? `<div class="bar-seg seg-yellow" style="width:${yellowPct.toFixed(1)}%"></div>` : ''}
          ${greenPct > 0 ? `<div class="bar-seg seg-green" style="width:${greenPct.toFixed(1)}%"></div>` : ''}
        </div>
        <span class="bar-val mono"><b class="risk-purple">${item.critical}</b>/<b class="risk-red">${item.red}</b>/${item.total} (${probPct}%)</span>
      </div>
    `;
  }).join('');
}

function buildChartItems() {
  return state.rows.map(row => {
    const m = getRowMetrics(row);
    return {
      index: row.index,
      well: row.well,
      field: row.field,
      depth: row.depth,
      riskPct: m.riskPct,
      zone: m.zone,
      displayRate: m.displayRate,
      isRatePredicted: m.isRatePredicted,
      predP10: m.predP10,
      predP90: m.predP90,
      cofScore: m.cofScore,
      cofLevel: m.cofLevel,
      riskOverrideApplied: m.riskOverrideApplied,
      topFactors: m.topFactors,
    };
  });
}

function renderGlobalShapChart(items) {
  const sums = new Map();
  const counts = new Map();
  items.forEach(item => {
    (item.topFactors || []).forEach(f => {
      if (f.shap_value === null || f.shap_value === undefined) return;
      sums.set(f.feature, (sums.get(f.feature) || 0) + f.shap_value);
      counts.set(f.feature, (counts.get(f.feature) || 0) + 1);
    });
  });

  const aggregated = [...sums.entries()].map(([feature, sum]) => ({
    feature,
    shap_value: sum / (counts.get(feature) || 1),
  }));

  renderShapChart($('globalShapChart'), aggregated);
}

function renderAllCharts() {
  const items = buildChartItems();
  const thr = state.threshold ?? state.server.threshold;
  const redThr = state.redThreshold ?? state.server.redThreshold;

  renderProbabilityHistogram($('probHistogramChart'), items, thr, redThr);

  // 1. Risk Matrix Scatter (Rate -> Depth -> RBI CoF; hide card if none available)
  const scatterBox = $('riskMatrixChart');
  const scatterCard = scatterBox ? scatterBox.closest('.card') : null;
  const topGrid = scatterCard ? scatterCard.closest('.analytics-grid') : null;
  const scatterRes = renderRiskMatrixScatter(scatterBox, items, state.hasRegression, openWellModal);

  const scatterSub = $('scatterSub');
  if (scatterSub && scatterRes.rendered) {
    scatterSub.textContent = scatterRes.mode === 'rate'
      ? 'Вероятность отказа (%) × Скорость коррозии (мм/год)'
      : scatterRes.mode === 'depth'
        ? 'Вероятность отказа (%) × Глубина скважины (м)'
        : 'Матрица RBI: Вероятность отказа PoF (%) × Последствия CoF';
  }
  if (scatterCard) {
    const hideScatter = state.rows.length > 0 && !scatterRes.rendered;
    scatterCard.hidden = hideScatter;
    if (topGrid) topGrid.classList.toggle('single-col', hideScatter);
  }

  // 2. Rate Interval Chart (p10-p90) OR Top-10 Highest Risk Wells when regression is skipped
  const rateBox = $('rateIntervalChart');
  const rateCard = rateBox ? rateBox.closest('.card') : null;
  const rateTitle = rateCard ? rateCard.querySelector('.card-head h2') : null;
  const rateSub = rateCard ? rateCard.querySelector('.card-head .card-sub') : null;
  const rateBadge = rateCard ? rateCard.querySelector('.card-head .badge') : null;
  const hasRates = state.hasRegression && items.some(x => x.isRatePredicted && x.displayRate !== null);

  if (hasRates) {
    if (rateTitle) rateTitle.textContent = 'Прогноз скорости коррозии (p10–p90)';
    if (rateSub) rateSub.textContent = 'Топ-10 скважин с доверительным интервалом';
    if (rateBadge) rateBadge.textContent = 'Range Chart';
    renderRateIntervalChart(rateBox, items, openWellModal);
  } else if (state.rows.length > 0) {
    if (rateTitle) rateTitle.textContent = 'Топ-10 скважин с наибольшим риском';
    if (rateSub) rateSub.textContent = 'Приоритетный список на диагностику (клик → карточка)';
    if (rateBadge) rateBadge.textContent = 'Топ риска';
    renderTopRiskWellsChart(rateBox, items, openWellModal);
  } else {
    if (rateTitle) rateTitle.textContent = 'Прогноз скорости коррозии (p10–p90)';
    if (rateSub) rateSub.textContent = 'Топ-10 скважин с доверительным интервалом';
    if (rateBadge) rateBadge.textContent = 'Range Chart';
    renderRateIntervalChart(rateBox, items, openWellModal);
  }

  renderGlobalShapChart(items);
}

function getFilteredSortedRows() {
  const q = $('searchInput').value.trim().toLowerCase();
  const zone = $('zoneFilter').value;
  const field = state.selectedField || 'all';

  const filtered = state.rows.filter(row => {
    const m = getRowMetrics(row);
    if (q && !row.well.toLowerCase().includes(q) && !row.field.toLowerCase().includes(q)) return false;
    if (zone !== 'all' && m.zone !== zone) return false;
    if (field !== 'all' && row.field !== field) return false;
    return true;
  });

  const { key, dir } = state.sort;
  const mult = dir === 'asc' ? 1 : -1;

  filtered.sort((a, b) => {
    const ma = getRowMetrics(a);
    const mb = getRowMetrics(b);
    switch (key) {
      case 'rank':
        return ((ma.rank ?? 999999) - (mb.rank ?? 999999)) * mult;
      case 'well':
        return a.well.localeCompare(b.well, 'ru') * mult;
      case 'risk':
        return ((ma.riskPct ?? -1) - (mb.riskPct ?? -1)) * mult;
      case 'zone':
        return (ma.zoneOrder - mb.zoneOrder) * mult;
      case 'rate':
        return ((ma.displayRate ?? -1) - (mb.displayRate ?? -1)) * mult;
      case 'field':
        return a.field.localeCompare(b.field, 'ru') * mult;
      case 'depth':
        return ((a.depth ?? -1) - (b.depth ?? -1)) * mult;
      default:
        return 0;
    }
  });

  return state.top20Only ? filtered.slice(0, 20) : filtered;
}

export function renderTable() {
  const rows = getFilteredSortedRows();
  const totalPages = Math.max(1, Math.ceil(rows.length / state.pageSize));
  if (state.page > totalPages) state.page = totalPages;

  $('rowCount').textContent = `${rows.length} из ${state.rows.length}`;

  if (!rows.length) {
    $('tableBody').innerHTML = `
      <tr>
        <td colspan="8" class="empty-cell">
          ${state.rows.length ? 'По заданным фильтрам ничего не найдено' : 'Загрузите файл <b>.xlsx</b> или <b>.csv</b> для расчёта рисков моделью ML_NKT'}
        </td>
      </tr>
    `;
    $('pagination').innerHTML = '';
    return;
  }

  const start = (state.page - 1) * state.pageSize;
  const slice = rows.slice(start, start + state.pageSize);

  $('tableBody').innerHTML = slice.map(row => {
    const m = getRowMetrics(row);
    const rankStr = m.rank !== null ? `#${m.rank}` : '—';
    const riskStr = m.riskPct !== null ? `${m.riskPct}%` : '—';
    const depthStr = row.depth !== null ? row.depth.toLocaleString('ru-RU') : '—';
    const factorsStr = (m.topFactors && m.topFactors.length)
      ? m.topFactors.map(f => f.display_value ? `${f.feature}: ${f.display_value}` : f.feature).join('; ')
      : (m.explanation || '—');

    let rateHtml = '—';
    if (m.isRatePredicted) {
      const rangeStr = (m.predP10 !== null && m.predP90 !== null)
        ? ` <span style="color:var(--text-muted);font-size:10px">[${m.predP10.toFixed(1)}–${m.predP90.toFixed(1)}]</span>`
        : '';
      rateHtml = `${m.displayRate.toFixed(2)}${rangeStr}`;
    }

    const riskCell = m.riskPct !== null
      ? `<div class="risk-cell-wrap">
           <span class="mono risk-val ${m.riskClass}">${riskStr}</span>
           <div class="risk-mini-track"><div class="risk-mini-fill ${m.fillClass}" style="width:${Math.min(100, m.riskPct)}%"></div></div>
         </div>`
      : '—';

    return `
      <tr data-row-index="${row.index}">
        <td class="mono">${rankStr}</td>
        <td class="well-id mono">${escapeHtml(row.well)}</td>
        <td>${riskCell}</td>
        <td><span class="pill ${m.pillClass}">${m.statusLabel}</span>${m.riskOverrideApplied ? '<span class="p0-badge" title="Активирован физический P0 Safety Override">P0</span>' : ''}</td>
        <td class="mono">${rateHtml}</td>
        <td>${escapeHtml(row.field)}</td>
        <td class="mono">${depthStr}</td>
        <td class="factors-cell" title="${escapeHtml(factorsStr)}">${escapeHtml(factorsStr)}</td>
      </tr>
    `;
  }).join('');

  document.querySelectorAll('.data-table th.sortable').forEach(th => {
    const ind = th.querySelector('.sort-ind');
    ind.textContent = th.dataset.sort === state.sort.key
      ? (state.sort.dir === 'asc' ? '▲' : '▼')
      : '';
  });

  $('pagination').innerHTML = `
    <button class="page-btn" id="prevPage" ${state.page <= 1 ? 'disabled' : ''}>← Назад</button>
    <span class="mono">${state.page} / ${totalPages}</span>
    <button class="page-btn" id="nextPage" ${state.page >= totalPages ? 'disabled' : ''}>Вперёд →</button>
  `;

  $('prevPage').onclick = () => { state.page -= 1; renderTable(); };
  $('nextPage').onclick = () => { state.page += 1; renderTable(); };
}

function renderFactorChipsHtml(factors, rawExplanation) {
  if (factors && factors.length) {
    return `<div class="factor-chips">${factors.map(f => {
      const val = f.shap_value;
      const cls = val === null || val === undefined ? '' : (val >= 0 ? 'pos' : 'neg');
      const valStr = f.display_value
        ? `: <b class="mono">${escapeHtml(f.display_value)}</b>`
        : (val === null || val === undefined ? '' : ` <b class="mono">${val >= 0 ? '+' : ''}${val.toFixed(3)}</b>`);
      const tip = val !== null && val !== undefined
        ? `Вклад SHAP: ${val >= 0 ? '+' : ''}${val.toFixed(3)} (${val >= 0 ? 'повышает риск' : 'снижает риск'})`
        : '';
      return `<span class="factor-chip ${cls}" title="${escapeHtml(tip)}">${escapeHtml(f.feature)}${valStr}</span>`;
    }).join('')}</div>`;
  }
  return `<p>${escapeHtml(rawExplanation || '—')}</p>`;
}

export function openWellModal(rowIndex) {
  const row = state.rows.find(r => r.index === Number(rowIndex));
  if (!row) return;
  const m = getRowMetrics(row);

  const predRateBlock = m.isRatePredicted
    ? `${m.displayRate.toFixed(2)} мм/год` +
      (m.predP10 !== null && m.predP90 !== null ? ` (${m.predP10.toFixed(2)}–${m.predP90.toFixed(2)})` : '')
    : '—';

  const rateExplHtml = m.rateExplanation
    ? `<div class="rec-box"><span>Пояснение модели скорости (${escapeHtml(m.predictionRegime || 'regression')})</span><p style="margin:0;font-size:12px">${escapeHtml(m.rateExplanation)}</p></div>`
    : '';

  const riskDetailStr = m.hasPhysics && m.mlRiskPct !== null && m.mlRiskPct !== m.riskPct
    ? `${m.riskPct}% <span style="font-size:11px;color:var(--text-muted);font-weight:500">(ML: ${m.mlRiskPct}%)</span>`
    : (m.riskPct !== null ? `${m.riskPct}%` : '—');

  const cofLabel = COF_LABELS[m.cofLevel] || m.cofLevel || '—';
  const cofClass = m.cofLevel ? `cof-${m.cofLevel}` : '';
  const statusRu = PHYSICS_STATUS_LABELS[m.physicsStatus] || m.physicsStatus || 'активен';

  const physHtml = m.hasPhysics
    ? `<div class="rbi-box ${m.riskOverrideApplied ? 'rbi-override' : ''}">
        <div class="rbi-head">
          <span class="rbi-title">Физический слой RBI · ${escapeHtml(statusRu)}</span>
          <div class="rbi-meta">
            ${m.cofLevel ? `<span class="rbi-pill ${cofClass}">CoF: ${escapeHtml(cofLabel)}${m.cofScore !== null ? ` (${m.cofScore})` : ''}</span>` : ''}
            ${m.physicsDeltaLogit !== null ? `<span class="rbi-pill mono">Δlogit: ${m.physicsDeltaLogit >= 0 ? '+' : ''}${m.physicsDeltaLogit.toFixed(2)}</span>` : ''}
            ${m.feco3ProtectionApplied ? '<span class="rbi-pill cof-low">Защита FeCO₃</span>' : ''}
          </div>
        </div>
        ${m.riskOverrideApplied
          ? `<div class="rbi-override-note">P0 Safety Override: ${escapeHtml(m.overrideReason || 'критический физический порог — принудительный перевод в высокий риск')}</div>`
          : ''}
        ${m.triggeredMechanisms.length
          ? `<div class="factor-chips">${m.triggeredMechanisms.map(tm => {
              const cls = tm.effect === 'dampen_pof'
                ? 'neg'
                : (tm.priority === 'P0' || tm.effect === 'increase_pof' ? 'pos' : 'warn');
              const dl = tm.delta_logit !== undefined && tm.delta_logit !== null && Number(tm.delta_logit) !== 0
                ? ` <b class="mono">${Number(tm.delta_logit) >= 0 ? '+' : ''}${Number(tm.delta_logit).toFixed(2)}</b>`
                : '';
              return `<span class="factor-chip ${cls}" title="${escapeHtml(tm.code || '')}">${escapeHtml(tm.priority ? `[${tm.priority}] ` : '')}${escapeHtml(tm.summary_ru || tm.code)}${dl}</span>`;
            }).join('')}</div>`
          : '<p class="rbi-sub-note" style="margin-top:0">Специальные физические барьеры (P0/P1/P2) не активированы.</p>'}
        ${m.cofDrivers.length
          ? `<p class="rbi-sub-note"><b>Драйверы последствий (CoF):</b> ${escapeHtml(m.cofDrivers.join(', '))}</p>`
          : ''}
        ${m.dataQualityWarnings.length
          ? `<p class="rbi-sub-note"><b>Замечания по данным:</b> ${escapeHtml(m.dataQualityWarnings.join(', '))}</p>`
          : ''}
      </div>`
    : '';

  $('modalWellTitle').textContent = `Скважина ${row.well}`;
  $('modalWellBody').innerHTML = `
    <div class="detail-grid">
      <div class="detail-item"><span>Месторождение</span><strong>${escapeHtml(row.field)}</strong></div>
      <div class="detail-item">
        <span>${m.hasPhysics ? 'Уровень риска (RBI)' : 'Уровень риска'}</span>
        <strong><span class="pill ${m.pillClass}">${m.statusLabel}</span>${m.riskOverrideApplied ? '<span class="p0-badge">P0</span>' : ''}</strong>
      </div>
      <div class="detail-item"><span>${m.hasPhysics ? 'Риск отказа (RBI / ML)' : 'Риск коррозии (ML)'}</span><strong class="mono ${m.riskClass}">${riskDetailStr}</strong></div>
      <div class="detail-item"><span>Приоритет${m.cofLevel ? ' / CoF' : ' (rank)'}</span><strong class="mono">${m.rank !== null ? '#' + m.rank : '—'}${m.cofLevel ? ' · ' + escapeHtml(cofLabel) : ''}</strong></div>
      <div class="detail-item"><span>Прогноз скорости (p10–p90)</span><strong class="mono">${predRateBlock}</strong></div>
      <div class="detail-item"><span>Глубина / Полнота данных</span><strong class="mono">${row.depth !== null ? row.depth.toLocaleString('ru-RU') + ' м' : '—'}${row.dataCompleteness !== null ? ` · <span class="${row.dataCompleteness >= 80 ? 'risk-green' : row.dataCompleteness >= 50 ? 'risk-yellow' : 'risk-red'}">${row.dataCompleteness.toFixed(0)}%</span>` : ''}</strong></div>
    </div>
    ${physHtml}
    <div class="detail-explanation">
      <span>Ключевые факторы риска ML (SHAP)</span>
      <div class="modal-shap-wrap" id="modalShapChart"></div>
      <div style="margin-top: 8px;">${renderFactorChipsHtml(m.topFactors, m.explanation)}</div>
    </div>
    ${rateExplHtml}
    <div class="rec-box"><span>${m.hasPhysics ? 'Инженерная рекомендация (RBI)' : 'Рекомендация по зоне'}</span><strong>${escapeHtml(m.recommendation)}</strong></div>
  `;
  renderShapChart($('modalShapChart'), m.topFactors);
  $('wellModal').classList.add('open');
}

export function exportFilteredCSV() {
  const rows = getFilteredSortedRows();
  if (!rows.length) return;
  const header = [
    'Приоритет', 'Скважина', 'Риск (RBI), %', 'Риск (ML), %', 'Уровень риска',
    'CoF', 'P0 Override', 'Δlogit (физика)', 'Физические механизмы',
    'Прогноз скорости, мм/год', 'p10, мм/год', 'p90, мм/год',
    'Месторождение', 'Глубина, м', 'Полнота данных, %', 'Факторы ML', 'Рекомендация',
  ];
  const body = rows.map(row => {
    const m = getRowMetrics(row);
    const mechs = (m.triggeredMechanisms || []).map(tm => `${tm.priority ? '[' + tm.priority + '] ' : ''}${tm.summary_ru || tm.code}`).join('; ');
    return [
      m.rank ?? '',
      row.well,
      m.riskPct ?? '',
      m.mlRiskPct ?? '',
      m.statusLabel,
      COF_LABELS[m.cofLevel] || m.cofLevel || '',
      m.riskOverrideApplied ? (m.overrideReason || 'Да') : '',
      m.physicsDeltaLogit !== null ? m.physicsDeltaLogit.toFixed(3) : '',
      mechs,
      m.isRatePredicted ? m.displayRate.toFixed(2) : '',
      m.predP10 !== null ? m.predP10.toFixed(2) : '',
      m.predP90 !== null ? m.predP90.toFixed(2) : '',
      row.field,
      row.depth ?? '',
      row.dataCompleteness ?? '',
      (m.topFactors && m.topFactors.length)
        ? m.topFactors.map(f => f.display_value ? `${f.feature}: ${f.display_value}` : f.feature).join('; ')
        : m.explanation,
      m.recommendation,
    ];
  });
  const csv = '\ufeff' + [header, ...body]
    .map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(';'))
    .join('\n');

  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  a.download = 'реестр_скважин.csv';
  a.click();
  URL.revokeObjectURL(a.href);
}


export function renderDevMetrics() {
  const cls = (state.modelMetrics && state.modelMetrics.classification) || {};
  const reg = (state.modelMetrics && state.modelMetrics.regression) || {};
  const live = state.liveMetrics || {};

  const prAucEl = $('devPrAuc');
  const prAucSubEl = $('devPrAucSub');
  if (prAucEl && prAucSubEl) {
    const basePr = cls.pr_auc !== null && cls.pr_auc !== undefined ? Number(cls.pr_auc) : null;
    const livePr = live.pr_auc !== null && live.pr_auc !== undefined ? Number(live.pr_auc) : null;

    if (basePr !== null) {
      prAucEl.textContent = basePr.toFixed(4);
      const srcTag = cls.source ? `${cls.source}` : 'artifact';
      const liveHtml = livePr !== null
        ? ` · <span class="dev-live-pill">на файле: ${livePr.toFixed(4)} (n=${live.n_cls})</span>`
        : '';
      prAucSubEl.innerHTML = `${escapeHtml(srcTag)}${cls.model_label ? ` · ${escapeHtml(cls.model_label)}` : ''}${liveHtml}`;
    } else if (livePr !== null) {
      prAucEl.textContent = livePr.toFixed(4);
      prAucSubEl.innerHTML = `<span class="dev-live-pill">на файле (n=${live.n_cls})</span>`;
    } else {
      prAucEl.textContent = '—';
      prAucSubEl.textContent = state.server.modelLoaded ? 'нет metrics.json / фактов' : 'модель не загружена';
    }
  }

  const r2El = $('devR2');
  const r2SubEl = $('devR2Sub');
  if (r2El && r2SubEl) {
    const baseR2 = reg.r2 !== null && reg.r2 !== undefined ? Number(reg.r2) : null;
    const liveR2 = live.r2 !== null && live.r2 !== undefined ? Number(live.r2) : null;

    if (baseR2 !== null) {
      r2El.textContent = baseR2.toFixed(4);
      const srcTag = reg.source ? `${reg.source}` : 'artifact';
      const liveHtml = liveR2 !== null
        ? ` · <span class="dev-live-pill">на файле: ${liveR2.toFixed(4)} (n=${live.n_reg})</span>`
        : '';
      r2SubEl.innerHTML = `${escapeHtml(srcTag)}${reg.model_label ? ` · ${escapeHtml(reg.model_label)}` : ''}${liveHtml}`;
    } else if (liveR2 !== null) {
      r2El.textContent = liveR2.toFixed(4);
      r2SubEl.innerHTML = `<span class="dev-live-pill">на файле (n=${live.n_reg})</span>`;
    } else {
      r2El.textContent = '—';
      r2SubEl.textContent = state.server.regModelLoaded ? 'нет metrics.json / фактов' : 'регрессия не загружена';
    }
  }

  const thrEl = $('devThresholds');
  const latEl = $('devLatency');
  if (thrEl && latEl) {
    const t1 = state.threshold ?? state.server.threshold;
    const t2 = state.redThreshold ?? state.server.redThreshold;
    thrEl.textContent = t1 !== null
      ? `${(t1 * 100).toFixed(1)}% / ${((t2 ?? t1) * 100).toFixed(1)}%`
      : '—';
    latEl.textContent = state.elapsedMs !== null
      ? `инференс: ${state.elapsedMs} мс`
      : 'ожидание расчёта';
  }
}

export function renderAll() {
  renderStatus();
  renderDevMetrics();
  renderKPIsAndDonut();
  renderAllCharts();
  renderFieldBars('allFieldsBars', 20);
  renderTable();
}
