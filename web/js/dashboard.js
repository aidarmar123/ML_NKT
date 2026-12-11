/** Dashboard rendering, 4-level RBI+ML risk index, TOP-20, similar wells, metrics, and engineer report. */

import { apiFetch } from './api.js';
import { getCurrentUser } from './auth.js';
import {
  renderProbabilityHistogram,
  renderRateIntervalChart,
  renderRiskMatrixScatter,
  renderRunsTrendChart,
  renderShapChart,
  renderTemperatureCorrosionChart,
  renderTopRiskWellsChart,
} from './charts.js';

const $ = id => document.getElementById(id);

const RECOMMENDATIONS = {
  critical: 'Первоочередной осмотр НКТ, проверка программы ингибирования и герметичности.',
  high: 'Необходима дополнительная диагностика НКТ и усиленный контроль ингибирования.',
  medium: 'Усиленный мониторинг параметров среды и плановая диагностика при очередном КРС.',
  low: 'Штатный режим эксплуатации и плановый контроль по регламенту.',
  unknown: 'Недостаточно данных для оценки',
};

const ZONE_META = {
  critical: { label: 'Критический', priority: '1-й приоритет (первоочередная)', pill: 'pill-critical', riskClass: 'risk-critical', fill: 'fill-critical', order: 1 },
  high: { label: 'Высокий', priority: '2-й приоритет (внеочередная)', pill: 'pill-red', riskClass: 'risk-red', fill: 'fill-red', order: 2 },
  medium: { label: 'Средний', priority: '3-й приоритет (наблюдение)', pill: 'pill-yellow', riskClass: 'risk-yellow', fill: 'fill-yellow', order: 3 },
  low: { label: 'Низкий', priority: '4-й приоритет (штатный)', pill: 'pill-green', riskClass: 'risk-green', fill: 'fill-green', order: 4 },
  unknown: { label: 'Нет оценки', priority: '—', pill: 'pill-muted', riskClass: '', fill: '', order: 5 },
};

const COF_LABELS = {
  catastrophic: 'Катастрофический',
  high: 'Высокий',
  medium: 'Средний',
  low: 'Низкий',
};

const PHYSICS_STATUS_LABELS = {
  full: 'полный расчёт',
  partial: 'частичные данные',
  minimal_cls_only: 'базовый расчёт',
  minimal: 'базовый расчёт',
  active: 'активен',
};

const DQ_LABELS = {
  h2s_ssc_unchecked: 'Нет данных по H₂S — риск сульфидного растрескивания (SSC) не проверен',
  abrasion_unchecked: 'Нет данных по КВЧ — риск абразивного износа не проверен',
  p_wh_placeholder_le_0_1: 'Давление на устье ≤ 0.1 атм (возможная заглушка в базе)',
  'p_wh_placeholder_le_0.1': 'Давление на устье ≤ 0.1 атм (возможная заглушка в базе)',
  p_res_missing: 'Отсутствует пластовое давление',
  water_ion_charge_imbalance: 'Дисбаланс зарядов ионов воды (|CBE| > 15%) — перепроверить хим. анализ',
  water_density_salinity_mismatch: 'Несоответствие плотности воды и общей минерализации',
  h2s_phase_mismatch: 'Противоречие между H₂S в воде и в газе',
  pump_depth_exceeds_well_depth: 'Глубина спуска насоса превышает глубину скважины',
  wall_thickness_combined_or_invalid: 'Комбинированная или нечисловая толщина стенки НКТ',
  mixed_steel_grades: 'Смешанные группы прочности стали по секциям колонны НКТ',
  h2s_low_wc_condensation_ssc_risk: 'Низкая обводнённость (<5%) при наличии H₂S не снимает риск SSC и конденсации влаги',
};

export const state = {
  rows: [],
  fileName: '',
  uploadedBy: '',
  hasRegression: false,
  elapsedMs: null,
  threshold: null,
  redThreshold: null,
  criticalThreshold: null,
  modelMetrics: { classification: {}, regression: {} },
  liveMetrics: null,
  server: {
    online: false,
    modelLoaded: false,
    regModelLoaded: false,
    similarityLoaded: false,
    similarityRefCount: 0,
    threshold: null,
    redThreshold: null,
    criticalThreshold: null,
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

function fmtMetric(v, digits = 3) {
  const n = toNumber(v);
  return n === null ? '—' : n.toFixed(digits);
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

function normalizeZone(rawZone, predLabel, prob, threshold, redThreshold, criticalThreshold, riskOverrideApplied = false) {
  if (rawZone !== undefined && rawZone !== null && String(rawZone).trim() !== '') {
    const z = String(rawZone).toLowerCase().trim();
    if (z.includes('crit') || z.includes('крит') || z.includes('purple')) return 'critical';
    if (z.includes('high') || z.includes('red') || z.includes('высок') || z.includes('красн')) return 'high';
    if (z.includes('med') || z.includes('yellow') || z.includes('сред') || z.includes('жёлт') || z.includes('желт')) return 'medium';
    if (z.includes('low') || z.includes('green') || z.includes('низ') || z.includes('зел')) return 'low';
  }
  if (riskOverrideApplied) return 'critical';
  if (prob !== null && prob !== undefined) {
    const tCrit = criticalThreshold ?? 0.5173;
    const tHi = redThreshold ?? 0.402;
    const tMed = threshold ?? 0.255;
    if (prob >= tCrit) return 'critical';
    if (prob >= tHi) return 'high';
    if (prob >= tMed) return 'medium';
    return 'low';
  }
  if (predLabel === 1) return 'high';
  if (predLabel === 0) return 'low';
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

  const hasPhysics = Boolean(record.failure_risk_zone || record.rbi_zone || record.physics_status || adjustedPof !== null);
  const prob = mlProb !== null ? mlProb : adjustedPof;

  const predLabel = toNumber(record.pred_label);
  const threshold = toNumber(record.threshold);
  const redThreshold = toNumber(record.red_threshold);
  const criticalThreshold = toNumber(record.critical_threshold);
  const rank = toNumber(record.risk_rank);

  // Physical RBI fields (src/physics.py)
  const physicsDeltaLogit = toNumber(record.physics_delta_logit);
  const cofLevel = record.cof_level ? String(record.cof_level).trim().toLowerCase() : '';
  const cofScore = toNumber(record.cof_score);
  const cofDrivers = Array.isArray(record.cof_drivers)
    ? record.cof_drivers
    : (record.cof_drivers ? String(record.cof_drivers).split(';').map(s => s.trim()).filter(Boolean) : []);
  const riskOverrideApplied = Boolean(record.risk_override_applied);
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

  const mlZone = normalizeZone(record.ml_risk_zone, predLabel, mlProb, threshold, redThreshold, criticalThreshold, false);
  const zone = normalizeZone(record.risk_zone || record.failure_risk_zone, predLabel, prob, threshold, redThreshold, criticalThreshold, riskOverrideApplied);

  return {
    well: String(well).trim(),
    prob,
    mlProb,
    adjustedPof,
    riskIndexScore: toNumber(record.risk_index_score),
    hasPhysics,
    predLabel,
    threshold,
    redThreshold,
    criticalThreshold,
    rank,
    zone,
    mlZone,
    priorityLabelRu: record.priority_label_ru || (ZONE_META[zone]?.priority ?? '—'),
    elevatedByRbi: Boolean(record.elevated_by_rbi),
    physicsDeltaLogit,
    cofLevel,
    cofScore,
    cofDrivers,
    riskOverrideApplied,
    overrideReason,
    feco3ProtectionApplied,
    physicsStatus,
    triggeredMechanisms,
    dataQualityWarnings,
    explanation: String(record.top_features_explanation ?? '').trim(),
    topFactors: Array.isArray(record.top_factors) ? record.top_factors : [],
    recommendation: String(record.recommendation || record.engineering_recommendation || RECOMMENDATIONS[zone] || '').trim(),
    predRate: toNumber(record.pred_rate_mm_yr),
    predP10: toNumber(record.pred_p10_mm_yr),
    predP90: toNumber(record.pred_p90_mm_yr),
    predictionRegime: record.prediction_regime ? String(record.prediction_regime).trim() : '',
    rateExplanation: String(record.rate_explanation ?? '').trim(),
    wallThicknessMm: toNumber(record.wall_thickness_mm),
    gost125LossMm: toNumber(record.gost_125_loss_mm),
    gost125Days: toNumber(record.gost_125_days),
    estInspectionIntervalDays: toNumber(record.est_inspection_interval_days),
    dataCompletenessPct: toNumber(record.data_completeness_pct ?? record.data_completeness),
    tempRes: toNumber(record.temp_res_c),
    tempWh: toNumber(record.temp_wh_ramey_c),
    waterCut: toNumber(record.water_cut),
    clMgL: toNumber(record.cl_mg_l),
    ph: toNumber(record.ph),
    factCorrosion: record.fact_corrosion !== undefined && record.fact_corrosion !== null ? Number(record.fact_corrosion) : null,
    factRate: toNumber(record.rate),
    similarWells: record.similar_wells || null,
  };
}

function getRowMetrics(row) {
  const p = row.prediction;
  const isRatePredicted = Boolean(p && p.predRate !== null);
  const displayRate = isRatePredicted ? p.predRate : null;
  const pct = p && p.prob !== null ? Math.round(p.prob * 1000) / 10 : null;
  const mlRiskPct = p && p.mlProb !== null ? Math.round(p.mlProb * 1000) / 10 : pct;
  const adjPofPct = p && p.adjustedPof !== null ? Math.round(p.adjustedPof * 1000) / 10 : null;
  const zone = p ? p.zone : 'unknown';
  const z = ZONE_META[zone] || ZONE_META.unknown;

  return {
    riskPct: pct,
    mlRiskPct,
    adjPofPct,
    hasPhysics: Boolean(p && p.hasPhysics),
    mlZone: p ? p.mlZone : 'unknown',
    physicsDeltaLogit: p ? p.physicsDeltaLogit : null,
    cofLevel: p ? (p.cofLevel || '') : '',
    cofScore: p ? p.cofScore : null,
    cofDrivers: p ? (p.cofDrivers || []) : [],
    riskOverrideApplied: Boolean(p && p.riskOverrideApplied),
    overrideReason: p ? (p.overrideReason || '') : '',
    feco3ProtectionApplied: Boolean(p && p.feco3ProtectionApplied),
    physicsStatus: p ? (p.physicsStatus || '') : '',
    dataQualityWarnings: p ? (p.dataQualityWarnings || []) : [],
    triggeredMechanisms: p ? (p.triggeredMechanisms || []) : [],
    zone,
    statusLabel: z.label,
    priorityLabel: (p && p.priorityLabelRu) || z.priority,
    pillClass: z.pill,
    riskClass: z.riskClass,
    fillClass: z.fill,
    zoneOrder: z.order,
    rank: p ? p.rank : null,
    elevatedByRbi: Boolean(p && p.elevatedByRbi),
    explanation: p ? p.explanation : '',
    topFactors: p ? (p.topFactors || []) : [],
    recommendation: (p && p.recommendation) || RECOMMENDATIONS[zone] || RECOMMENDATIONS.unknown,
    displayRate,
    isRatePredicted,
    predP10: p ? p.predP10 : null,
    predP90: p ? p.predP90 : null,
    predictionRegime: p ? p.predictionRegime : '',
    rateExplanation: p ? p.rateExplanation : '',
    wallThicknessMm: p ? p.wallThicknessMm : null,
    gost125LossMm: p ? p.gost125LossMm : null,
    gost125Days: p ? p.gost125Days : null,
    estInspectionIntervalDays: p ? p.estInspectionIntervalDays : null,
    dataCompletenessPct: p ? p.dataCompletenessPct : null,
    tempRes: p ? p.tempRes : null,
    tempWh: p ? p.tempWh : null,
    waterCut: p ? p.waterCut : null,
    clMgL: p ? p.clMgL : null,
    ph: p ? p.ph : null,
    factCorrosion: p ? p.factCorrosion : null,
    factRate: p ? p.factRate : null,
    similarWells: p ? p.similarWells : null,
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
  state.criticalThreshold = payload.critical_threshold ?? null;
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
      similarityLoaded: Boolean(data.similarity_loaded),
      similarityRefCount: Number(data.similarity_reference_count || 0),
      threshold: data.threshold ?? null,
      redThreshold: data.red_threshold ?? null,
      criticalThreshold: data.critical_threshold ?? null,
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
      similarityLoaded: false,
      similarityRefCount: 0,
      threshold: null,
      redThreshold: null,
      criticalThreshold: null,
      error: err.message,
    };
  }
  renderStatus();
  renderDevMetrics();
  renderConfusionMatrixCard();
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
  if (!tbody) return;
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
    throw new Error('Нет связи с локальным сервером FastAPI. Запустите server.py.');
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

/* ---------- Field Autocomplete ---------- */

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

/* ---------- Rendering ---------- */

function renderStatus() {
  const srv = state.server;
  if (srv.online && srv.modelLoaded) {
    $('modelStatusDot').className = 'dot dot-green';
    $('modelStatusTitle').textContent = srv.regModelLoaded
      ? 'ML v5 + Скорость + RBI'
      : 'ML v5 + RBI активны';
    const t1 = srv.threshold !== null ? `${Math.round(srv.threshold * 100)}%` : '—';
    const t2 = srv.redThreshold !== null ? `${Math.round(srv.redThreshold * 100)}%` : '—';
    const t3 = srv.criticalThreshold !== null ? `${Math.round(srv.criticalThreshold * 100)}%` : '—';
    const simStr = srv.similarityLoaded ? ` · Аналоги (${srv.similarityRefCount})` : '';
    $('modelStatusDesc').textContent = `Пороги: ${t1}/${t2}/${t3}${simStr}`;
  } else if (srv.online && !srv.modelLoaded) {
    $('modelStatusDot').className = 'dot dot-red';
    $('modelStatusTitle').textContent = 'Модель не загружена';
    $('modelStatusDesc').textContent = srv.error || 'Нет artifacts/model.joblib.';
  } else {
    $('modelStatusDot').className = 'dot dot-red';
    $('modelStatusTitle').textContent = 'Нет связи с сервером';
    $('modelStatusDesc').textContent = 'Запустите server.py / start_demo.bat.';
  }

  $('tableNotice').textContent = state.elapsedMs
    ? `Расчёт модели + RBI + поиск аналогов выполнен за ${state.elapsedMs} мс. Кликните по строке для карточки скважины.`
    : 'Кликните по строке для открытия карточки скважины, аналогов и рекомендаций.';

  const byStr = state.uploadedBy ? ` · загрузил: ${state.uploadedBy}` : '';
  $('fileMeta').textContent = state.fileName
    ? `${state.fileName} · ${state.rows.length} скважин${byStr}`
    : 'Файл данных не загружен';

  const disabled = state.rows.length === 0;
  $('exportBtn').disabled = disabled;
  if ($('reportBtn')) $('reportBtn').disabled = disabled;
  if ($('top20ReportBtn')) $('top20ReportBtn').disabled = disabled;
}

function renderKPIsAndDonut() {
  const total = state.rows.length;
  let critical = 0;
  let high = 0;
  let medium = 0;
  let low = 0;
  const rates = [];

  state.rows.forEach(row => {
    const m = getRowMetrics(row);
    if (m.zone === 'critical') critical += 1;
    else if (m.zone === 'high') high += 1;
    else if (m.zone === 'medium') medium += 1;
    else if (m.zone === 'low') low += 1;
    if (m.displayRate !== null) rates.push(m.displayRate);
  });

  const avgRate = rates.length ? (rates.reduce((a, b) => a + b, 0) / rates.length) : null;

  $('kpiTotal').textContent = total || '—';
  $('kpiSourceBadge').textContent = total ? 'Оценено ML v5 + RBI' : 'Ожидание файла';
  if ($('kpiCritical')) $('kpiCritical').textContent = total ? critical : '—';
  if ($('kpiCriticalShare')) $('kpiCriticalShare').textContent = total ? `${Math.round((critical / total) * 100)}% от фонда` : 'Первоочередная проверка';
  $('kpiHigh').textContent = total ? high : '—';
  $('kpiHighShare').textContent = total ? `${Math.round((high / total) * 100)}% от фонда` : 'Необходима проверка';
  $('kpiMedium').textContent = total ? medium : '—';
  $('kpiMediumSub').textContent = total ? `${Math.round((medium / total) * 100)}% от фонда` : 'Требуется наблюдение';
  $('kpiAvgRate').textContent = (state.hasRegression && avgRate !== null) ? avgRate.toFixed(2) : '—';
  $('kpiRateSub').textContent = state.hasRegression ? 'ср. прогноз, мм/год' : 'Модель регрессии не активна';

  $('donutTotal').textContent = total || '—';
  if ($('legCritVal')) $('legCritVal').textContent = total ? critical : '—';
  $('legRedVal').textContent = total ? high : '—';
  $('legYellowVal').textContent = total ? medium : '—';
  $('legGreenVal').textContent = total ? low : '—';

  if (total > 0) {
    const d1 = (critical / total) * 360;
    const d2 = d1 + (high / total) * 360;
    const d3 = d2 + (medium / total) * 360;
    $('donutChart').style.background = `conic-gradient(
      var(--critical) 0deg ${d1}deg,
      var(--red) ${d1}deg ${d2}deg,
      var(--yellow) ${d2}deg ${d3}deg,
      var(--green) ${d3}deg 360deg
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
    if (!map.has(f)) map.set(f, { field: f, total: 0, critical: 0, high: 0, medium: 0, low: 0 });
    const item = map.get(f);
    item.total += 1;
    const z = getRowMetrics(row).zone;
    if (z === 'critical') item.critical += 1;
    else if (z === 'high') item.high += 1;
    else if (z === 'medium') item.medium += 1;
    else if (z === 'low') item.low += 1;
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
    .sort((a, b) => ((b.critical * 1.5 + b.high + b.medium * 0.5) / b.total) - ((a.critical * 1.5 + a.high + a.medium * 0.5) / a.total) || (b.critical + b.high) - (a.critical + a.high))
    .slice(0, limit);

  container.innerHTML = sorted.map(item => {
    const critPct = (item.critical / item.total) * 100;
    const hiPct = (item.high / item.total) * 100;
    const medPct = (item.medium / item.total) * 100;
    const lowPct = (item.low / item.total) * 100;
    const hiCount = item.critical + item.high;
    const probPct = Math.round(((hiCount + item.medium) / item.total) * 100);
    const titleTip = `${item.field}: критический ${item.critical}, высокий ${item.high}, средний ${item.medium}, низкий ${item.low} (всего ${item.total})`;
    return `
      <div class="bar-row bar-row-detailed" title="${escapeHtml(titleTip)}">
        <span class="bar-label">${escapeHtml(item.field)}</span>
        <div class="bar-track bar-track-stacked">
          ${critPct > 0 ? `<div class="bar-seg seg-purple" style="width:${critPct.toFixed(1)}%"></div>` : ''}
          ${hiPct > 0 ? `<div class="bar-seg seg-red" style="width:${hiPct.toFixed(1)}%"></div>` : ''}
          ${medPct > 0 ? `<div class="bar-seg seg-yellow" style="width:${medPct.toFixed(1)}%"></div>` : ''}
          ${lowPct > 0 ? `<div class="bar-seg seg-green" style="width:${lowPct.toFixed(1)}%"></div>` : ''}
        </div>
        <span class="bar-val mono"><b class="risk-critical">${item.critical}</b>/<b class="risk-red">${item.high}</b>/${item.total} (${probPct}%)</span>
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
      statusLabel: m.statusLabel,
      displayRate: m.displayRate,
      isRatePredicted: m.isRatePredicted,
      predP10: m.predP10,
      predP90: m.predP90,
      tempRes: m.tempRes,
      tempWh: m.tempWh,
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
  const critThr = state.criticalThreshold ?? state.server.criticalThreshold;

  renderProbabilityHistogram($('probHistogramChart'), items, thr, redThr, critThr);

  // 1. Risk Matrix Scatter (Rate -> Depth -> RBI CoF; hide card if none available)
  const scatterBox = $('riskMatrixChart');
  const scatterCard = scatterBox ? scatterBox.closest('.card') : null;
  const topGrid = scatterCard ? scatterCard.closest('.analytics-grid') : null;
  const scatterRes = renderRiskMatrixScatter(scatterBox, items, state.hasRegression, openWellModal);

  const scatterSub = $('scatterSub');
  if (scatterSub && scatterRes.rendered) {
    scatterSub.textContent = scatterRes.mode === 'rate'
      ? 'Вероятность наличия коррозии (%) × Скорость коррозии (мм/год)'
      : scatterRes.mode === 'depth'
        ? 'Вероятность наличия коррозии (%) × Глубина скважины (м)'
        : 'Матрица RBI: Вероятность коррозии (%) × Последствия CoF';
  }
  if (scatterCard) {
    const hideScatter = state.rows.length > 0 && !scatterRes.rendered;
    scatterCard.hidden = hideScatter;
    if (topGrid) topGrid.classList.toggle('single-col', hideScatter);
  }

  renderTemperatureCorrosionChart($('tempCorrosionChart'), items, openWellModal);

  // 2. Rate Interval Chart (p10-p90) OR Top-10 Highest Risk Wells when regression is skipped
  const rateBox = $('rateIntervalChart');
  const rateCard = rateBox ? rateBox.closest('.card') : null;
  const rateTitle = rateCard ? rateCard.querySelector('.card-head h2') : null;
  const rateSub = rateCard ? rateCard.querySelector('.card-head .card-sub') : null;
  const rateBadge = rateCard ? rateCard.querySelector('.card-head .badge') : null;
  const hasRates = state.hasRegression && items.some(x => x.isRatePredicted && x.displayRate !== null);

  if (hasRates) {
    if (rateTitle) rateTitle.textContent = 'Прогноз скорости коррозии (p10–p90)';
    if (rateSub) rateSub.textContent = 'Топ-10 скважин с 80%-м доверительным интервалом';
    if (rateBadge) rateBadge.textContent = 'Range Chart';
    renderRateIntervalChart(rateBox, items, openWellModal);
  } else if (state.rows.length > 0) {
    if (rateTitle) rateTitle.textContent = 'Топ-10 скважин с наибольшим риском';
    if (rateSub) rateSub.textContent = 'Приоритетный список на диагностику (клик → карточка)';
    if (rateBadge) rateBadge.textContent = 'Топ риска';
    renderTopRiskWellsChart(rateBox, items, openWellModal);
  } else {
    if (rateTitle) rateTitle.textContent = 'Прогноз скорости коррозии (p10–p90)';
    if (rateSub) rateSub.textContent = 'Топ-10 скважин с 80%-м доверительным интервалом';
    if (rateBadge) rateBadge.textContent = 'Range Chart';
    renderRateIntervalChart(rateBox, items, openWellModal);
  }
  renderGlobalShapChart(items);
}

function renderTop20Table() {
  const tbody = $('top20Body');
  if (!tbody) return;
  if (!state.rows.length) {
    tbody.innerHTML = '<tr><td colspan="8" class="empty-cell">Загрузите файл данных для формирования списка ТОП-20 критичных скважин</td></tr>';
    return;
  }

  const top20 = [...state.rows]
    .sort((a, b) => (getRowMetrics(a).rank ?? 999999) - (getRowMetrics(b).rank ?? 999999))
    .slice(0, 20);

  if ($('top20Badge')) {
    const nCrit = top20.filter(r => getRowMetrics(r).zone === 'critical').length;
    const nHi = top20.filter(r => getRowMetrics(r).zone === 'high').length;
    $('top20Badge').textContent = `ТОП-${top20.length}: Критических ${nCrit} · Высоких ${nHi}`;
  }

  tbody.innerHTML = top20.map(row => {
    const m = getRowMetrics(row);
    const rateHtml = m.isRatePredicted
      ? `${m.displayRate.toFixed(2)}` + (m.predP10 !== null && m.predP90 !== null ? ` <span style="color:var(--text-muted);font-size:10px">[${m.predP10.toFixed(1)}–${m.predP90.toFixed(1)}]</span>` : '')
      : '—';
    const rbiTag = m.riskOverrideApplied
      ? '<span class="p0-badge" title="Активирован физический P0 Safety Override">P0</span>'
      : (m.elevatedByRbi ? '<span class="rbi-tag" title="Приоритет повышен физическим RBI-слоем">RBI↑</span>' : '');
    const factorsStr = (m.topFactors && m.topFactors.length)
      ? m.topFactors.map(f => f.display_value ? `${f.feature}: ${f.display_value}` : f.feature).join('; ')
      : (m.explanation || '—');
    return `
      <tr data-row-index="${row.index}">
        <td class="mono"><b>#${m.rank ?? '—'}</b></td>
        <td class="well-id mono">${escapeHtml(row.well)}</td>
        <td>${escapeHtml(row.field)}</td>
        <td class="mono ${m.riskClass}"><b>${m.riskPct !== null ? m.riskPct + '%' : '—'}</b></td>
        <td class="mono">${rateHtml}</td>
        <td><span class="pill ${m.pillClass}">${m.statusLabel}</span>${rbiTag}</td>
        <td style="font-size:11.5px">${escapeHtml(m.priorityLabel)}</td>
        <td class="factors-cell" title="${escapeHtml(factorsStr)}">${escapeHtml(factorsStr)}</td>
      </tr>
    `;
  }).join('');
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
      case 'rank': return ((ma.rank ?? 999999) - (mb.rank ?? 999999)) * mult;
      case 'well': return a.well.localeCompare(b.well, 'ru') * mult;
      case 'risk': return ((ma.riskPct ?? -1) - (mb.riskPct ?? -1)) * mult;
      case 'zone': return (ma.zoneOrder - mb.zoneOrder) * mult;
      case 'rate': return ((ma.displayRate ?? -1) - (mb.displayRate ?? -1)) * mult;
      case 'field': return a.field.localeCompare(b.field, 'ru') * mult;
      case 'depth': return ((a.depth ?? -1) - (b.depth ?? -1)) * mult;
      default: return 0;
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
          ${state.rows.length ? 'По заданным фильтрам ничего не найдено' : 'Загрузите файл <b>.xlsx</b> или <b>.csv</b> для расчёта индекса риска моделью ML_NKT'}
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
    const rbiTag = m.riskOverrideApplied
      ? '<span class="p0-badge" title="Активирован физический P0 Safety Override">P0</span>'
      : (m.elevatedByRbi ? '<span class="rbi-tag" title="Приоритет повышен физическим RBI-слоем">RBI↑</span>' : '');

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
        <td><span class="pill ${m.pillClass}">${m.statusLabel}</span>${rbiTag}</td>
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

function renderSimilarWellsHtml(sim) {
  if (!sim || !sim.available) {
    return '<div class="empty-mini">База аналогов не подключена</div>';
  }
  const ratePct = sim.similar_corrosion_rate !== null && sim.similar_corrosion_rate !== undefined
    ? `${Math.round(sim.similar_corrosion_rate * 100)}%`
    : '—';
  const thrPct = Math.round((sim.threshold ?? 0.7) * 100);
  const analogs = Array.isArray(sim.analogs) ? sim.analogs : [];

  const cardsHtml = analogs.length
    ? analogs.map(a => {
      const factBadge = a.fact_corrosion === 1
        ? '<span class="pill pill-red">Факт: коррозия</span>'
        : a.fact_corrosion === 0
          ? '<span class="pill pill-green">Факт: не выявлено</span>'
          : '<span class="pill pill-muted">Факт: н/д</span>';
      const rateBadge = a.rate_mm_yr !== null && a.rate_mm_yr !== undefined
        ? `<span class="rbi-tag">AR факт: ${a.rate_mm_yr} мм/год</span>`
        : '';
      const matchStr = (a.matching_features || []).join(' · ') || '—';
      const diffStr = (a.differing_features || []).join(' · ') || 'существенных отличий нет';
      return `
        <div class="analog-card">
          <div class="analog-head">
            <div>
              <strong class="mono">${escapeHtml(a.well)}</strong>
              <span class="analog-meta"> · ${escapeHtml(a.field)} (${escapeHtml(a.split_ru || a.split)})</span>
            </div>
            <div>
              <span class="pill ${a.above_threshold ? 'pill-green' : 'pill-muted'}">Сходство ${a.similarity_pct}%</span>
              ${factBadge}${rateBadge}
            </div>
          </div>
          <div class="analog-diff-line"><b>Совпадают:</b> ${escapeHtml(matchStr)}</div>
          <div class="analog-diff-line"><b>Отличия (выбранная vs аналог):</b> ${escapeHtml(diffStr)}</div>
        </div>
      `;
    }).join('')
    : '<div class="empty-mini">Похожих аналогов в базе не найдено</div>';

  return `
    <div class="analog-summary-bar">
      <span>Похожих в базе (≥${thrPct}%): <strong class="mono">${sim.similar_count}</strong> из ${sim.reference_total}</span>
      <span>Доля коррозии у аналогов: <strong class="mono">${ratePct}</strong></span>
    </div>
    <div class="analogs-list">${cardsHtml}</div>
    <div class="gost-note">${escapeHtml(sim.method || '')}</div>
  `;
}

export function openWellModal(rowIndex) {
  const row = state.rows.find(r => r.index === Number(rowIndex));
  if (!row) return;
  const m = getRowMetrics(row);

  const predRateBlock = m.isRatePredicted
    ? `${m.displayRate.toFixed(2)} мм/год` +
      (m.predP10 !== null && m.predP90 !== null ? ` [${m.predP10.toFixed(2)}–${m.predP90.toFixed(2)}]` : '')
    : '—';

  const tempStr = m.tempRes !== null
    ? `${m.tempRes.toFixed(1)} °C` + (m.tempWh !== null ? ` / устье ≈ ${m.tempWh.toFixed(1)} °C (Рамей)` : '')
    : '—';

  const gostHtml = (m.wallThicknessMm !== null && m.gost125LossMm !== null)
    ? `<div class="modal-section">
         <div class="modal-section-title">
           <span>Нормативный ориентир ГОСТ 633-80 / 31446-2017 (12,5% толщины стенки)</span>
           <span class="mono">Стенка ${m.wallThicknessMm} мм</span>
         </div>
         <div style="font-size:12.5px">
           Допустимое утонение (12,5%): <strong class="mono">${m.gost125LossMm} мм</strong> (остаточная стенка ≥ ${(m.wallThicknessMm - m.gost125LossMm).toFixed(2)} мм).
           ${m.gost125Days !== null ? `Консервативный ориентир до 12,5% при скорости ${m.displayRate.toFixed(2)} мм/год: <strong class="mono">≈ ${m.gost125Days} сут</strong>` : ''}${m.estInspectionIntervalDays !== null ? ` (интервал инспекции 0.5×T₁₂%: <strong class="mono">≈ ${m.estInspectionIntervalDays} сут</strong>).` : (m.gost125Days !== null ? '.' : '')}
         </div>
         <div class="gost-note">Примечание: регрессия обучена на скорости сквозного пробоя (AR = 365·стенка/ННО), а не равномерного износа — ориентир используется как консервативный горизонт раннего контроля.</div>
       </div>`
    : '';

  const dqHtml = m.dataQualityWarnings.length
    ? `<div class="modal-section">
         <div class="modal-section-title"><span>Аудит качества входных данных (что перепроверить)</span></div>
         <ul class="dq-list">
           ${m.dataQualityWarnings.map(w => `<li>${escapeHtml(DQ_LABELS[w] || w)}</li>`).join('')}
         </ul>
       </div>`
    : '';

  const rateExplHtml = m.rateExplanation
    ? `<div class="rec-box"><span>Пояснение модели скорости (${escapeHtml(m.predictionRegime || 'regression')})</span><p style="margin:0;font-size:12px">${escapeHtml(m.rateExplanation)}</p></div>`
    : '';

  const rbiNote = m.riskOverrideApplied
    ? ' <span class="p0-badge">P0</span>'
    : (m.elevatedByRbi ? ' <span class="rbi-tag">Повышен RBI</span>' : '');
  const compVal = m.dataCompletenessPct ?? row.dataCompleteness;
  const compNote = compVal !== null && compVal !== undefined
    ? ` <span class="rbi-tag" title="Доля заполненных входных параметров скважины">Полнота данных: ${Math.round(compVal)}%</span>`
    : '';

  const probDetailStr = m.hasPhysics && m.adjPofPct !== null && m.adjPofPct !== m.riskPct
    ? `${m.riskPct}% <span style="font-size:11px;color:var(--text-muted);font-weight:500">(с RBI: ${m.adjPofPct}%)</span>`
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
      </div>`
    : '';

  $('modalWellTitle').innerHTML = `Скважина ${escapeHtml(row.well)}${compNote}`;
  $('modalWellBody').innerHTML = `
    <div class="detail-grid">
      <div class="detail-item"><span>Месторождение</span><strong>${escapeHtml(row.field)}</strong></div>
      <div class="detail-item"><span>Уровень приоритета (Индекс риска)</span><strong><span class="pill ${m.pillClass}">${m.statusLabel}</span>${rbiNote}</strong></div>
      <div class="detail-item"><span>Вероятность наличия коррозии (ML)</span><strong class="mono ${m.riskClass}">${probDetailStr}</strong></div>
      <div class="detail-item"><span>Прогноз скорости коррозии [p10–p90]</span><strong class="mono">${predRateBlock}</strong></div>
      <div class="detail-item"><span>Приоритет проверки${m.cofLevel ? ' / CoF' : ''}</span><strong class="mono">${m.rank !== null ? '#' + m.rank : '—'}${m.cofLevel ? ' · ' + escapeHtml(cofLabel) : ''}</strong></div>
      <div class="detail-item"><span>Температура (пласт / устье)</span><strong class="mono" style="font-size:12px">${tempStr}</strong></div>
    </div>

    <div class="rec-box"><span>Адресные рекомендации инженеру</span><strong>${escapeHtml(m.recommendation)}</strong></div>

    ${physHtml}

    <div class="detail-explanation">
      <span>Ключевые факторы вероятности коррозии (SHAP)</span>
      <div class="modal-shap-wrap" id="modalShapChart"></div>
      <div style="margin-top: 8px;">${renderFactorChipsHtml(m.topFactors, m.explanation)}</div>
    </div>

    ${rateExplHtml}
    ${gostHtml}
    ${dqHtml}

    <div class="modal-section">
      <div class="modal-section-title">
        <span>Похожие скважины-аналоги из эталонной базы</span>
        <span class="mono">порог ≥ 70%</span>
      </div>
      ${renderSimilarWellsHtml(m.similarWells)}
    </div>
  `;
  renderShapChart($('modalShapChart'), m.topFactors);
  $('wellModal').classList.add('open');
}

export function renderConfusionMatrixCard() {
  const box = $('confusionMatrixBox');
  if (!box) return;

  const live = state.liveMetrics || {};
  const cls = (state.modelMetrics && state.modelMetrics.classification) || {};

  const useLive = Boolean(live.confusion_matrix && live.n_cls >= 2);
  const src = useLive ? live : cls;
  const cm = src.confusion_matrix;

  if (!cm) {
    box.innerHTML = '<div class="empty-mini">Загрузите файл с фактической разметкой или проверьте artifacts/metrics.json</div>';
    return;
  }

  if ($('cmBadge')) $('cmBadge').textContent = useLive ? `файл (n=${live.n_cls})` : (cls.source || 'test');
  if ($('cmSourceSub')) {
    $('cmSourceSub').textContent = useLive
      ? `Сравнение прогноза и факта на загруженном файле (порог t=${((state.threshold ?? 0.25) * 100).toFixed(1)}%)`
      : `Закрытая тестовая выборка (${cls.model_label || 'ML_NKT'})`;
  }

  box.innerHTML = `
    <div class="cm-wrap">
      <div></div>
      <div class="cm-head">Прогноз: Коррозия (1)</div>
      <div class="cm-head">Прогноз: Норма (0)</div>

      <div class="cm-row-label">Факт: Коррозия (1)</div>
      <div class="cm-cell cm-tp"><strong class="mono">${cm.tp}</strong><span>TP (выявлено)</span></div>
      <div class="cm-cell cm-fn"><strong class="mono">${cm.fn}</strong><span>FN (пропуск)</span></div>

      <div class="cm-row-label">Факт: Норма (0)</div>
      <div class="cm-cell cm-fp"><strong class="mono">${cm.fp}</strong><span>FP (ложн. тревога)</span></div>
      <div class="cm-cell cm-tn"><strong class="mono">${cm.tn}</strong><span>TN (верно исключ.)</span></div>
    </div>
    <div class="metrics-pills-row">
      <div class="metric-pill"><span>F1 (осн.):</span><strong class="mono">${fmtMetric(src.f1)}</strong></div>
      <div class="metric-pill"><span>Recall:</span><strong class="mono">${fmtMetric(src.recall)}</strong></div>
      <div class="metric-pill"><span>Precision:</span><strong class="mono">${fmtMetric(src.precision)}</strong></div>
      <div class="metric-pill"><span>Specificity:</span><strong class="mono">${fmtMetric(src.specificity)}</strong></div>
      <div class="metric-pill"><span>NPV:</span><strong class="mono">${fmtMetric(src.npv)}</strong></div>
      <div class="metric-pill"><span>F2:</span><strong class="mono">${fmtMetric(src.f2)}</strong></div>
      <div class="metric-pill"><span>PR-AUC:</span><strong class="mono">${fmtMetric(src.pr_auc)}</strong></div>
    </div>
  `;
}

export function renderDevMetrics() {
  const cls = (state.modelMetrics && state.modelMetrics.classification) || {};
  const reg = (state.modelMetrics && state.modelMetrics.regression) || {};
  const live = state.liveMetrics || {};
  const useLive = Boolean(live.n_cls >= 2 && live.f1 !== undefined && live.f1 !== null);
  const cSrc = useLive ? live : cls;

  if ($('devF1') && $('devF1Sub')) {
    if (cSrc.f1 !== undefined && cSrc.f1 !== null) {
      $('devF1').textContent = `${fmtMetric(cSrc.f1)} / ${fmtMetric(cSrc.recall)} / ${fmtMetric(cSrc.precision)}`;
      $('devF1Sub').textContent = useLive ? `на файле (n=${live.n_cls})` : `${cls.source || 'test'} · F2=${fmtMetric(cSrc.f2)}`;
    } else {
      $('devF1').textContent = '—';
      $('devF1Sub').textContent = 'нет metrics.json';
    }
  }

  if ($('devPrAuc') && $('devPrAucSub')) {
    if (cSrc.pr_auc !== undefined && cSrc.pr_auc !== null) {
      $('devPrAuc').textContent = `${fmtMetric(cSrc.specificity)} / ${fmtMetric(cSrc.npv)} / ${fmtMetric(cSrc.pr_auc)}`;
      $('devPrAucSub').textContent = cls.model_label ? cls.model_label : (cls.source || 'artifact');
    } else {
      $('devPrAuc').textContent = '—';
      $('devPrAucSub').textContent = state.server.modelLoaded ? 'нет metrics.json' : 'модель не загружена';
    }
  }

  if ($('devR2') && $('devR2Sub')) {
    const baseR2 = reg.r2 !== null && reg.r2 !== undefined ? Number(reg.r2) : null;
    const liveR2 = live.r2 !== null && live.r2 !== undefined ? Number(live.r2) : null;
    if (liveR2 !== null) {
      $('devR2').textContent = `${liveR2.toFixed(3)} / ${fmtMetric(live.mae, 2)}`;
      $('devR2Sub').textContent = `на файле (n=${live.n_reg}) · test R²=${baseR2 !== null ? baseR2.toFixed(3) : '—'}`;
    } else if (baseR2 !== null) {
      $('devR2').textContent = `${baseR2.toFixed(3)} / ${fmtMetric(reg.mae, 2)}`;
      $('devR2Sub').textContent = `${reg.source || 'test'} · R²_log=${fmtMetric(reg.r2_log)}`;
    } else {
      $('devR2').textContent = '—';
      $('devR2Sub').textContent = state.server.regModelLoaded ? 'нет metrics.json' : 'регрессия не загружена';
    }
  }

  if ($('devThresholds') && $('devLatency')) {
    const t1 = state.threshold ?? state.server.threshold;
    const t2 = state.redThreshold ?? state.server.redThreshold;
    const t3 = state.criticalThreshold ?? state.server.criticalThreshold;
    $('devThresholds').textContent = t1 !== null
      ? `${(t1 * 100).toFixed(0)}% / ${((t2 ?? t1) * 100).toFixed(0)}% / ${((t3 ?? t2 ?? t1) * 100).toFixed(0)}%`
      : '—';
    $('devLatency').textContent = state.elapsedMs !== null
      ? `инференс + аналоги: ${state.elapsedMs} мс`
      : 'ожидание расчёта';
  }
}

export function exportFilteredCSV() {
  const rows = getFilteredSortedRows();
  if (!rows.length) return;
  const header = [
    'Приоритет', 'Скважина', 'Месторождение', 'Вероятность наличия коррозии (ML), %',
    'Индекс PoF (с RBI), %', 'Уровень риска', 'Категория приоритета',
    'CoF', 'P0 Override', 'Δlogit (физика)', 'Физические механизмы',
    'Прогноз скорости, мм/год', 'p10, мм/год', 'p90, мм/год',
    'Ориентир ГОСТ 12.5% (сут)', 'T пластовая, °C', 'T устьевая Рамей, °C',
    'Глубина, м', 'Полнота данных, %', 'Похожих аналогов (>=70%)',
    'Ключевые факторы (SHAP)', 'Рекомендации инженеру',
  ];
  const body = rows.map(row => {
    const m = getRowMetrics(row);
    const mechs = (m.triggeredMechanisms || []).map(tm => `${tm.priority ? '[' + tm.priority + '] ' : ''}${tm.summary_ru || tm.code}`).join('; ');
    const factorsCsv = (m.topFactors && m.topFactors.length)
      ? m.topFactors.map(f => f.display_value ? `${f.feature}: ${f.display_value}` : f.feature).join('; ')
      : m.explanation;
    return [
      m.rank ?? '',
      row.well,
      row.field,
      m.riskPct ?? '',
      m.adjPofPct ?? '',
      m.statusLabel,
      m.priorityLabel,
      COF_LABELS[m.cofLevel] || m.cofLevel || '',
      m.riskOverrideApplied ? (m.overrideReason || 'Да') : (m.elevatedByRbi ? 'RBI↑' : ''),
      m.physicsDeltaLogit !== null ? m.physicsDeltaLogit.toFixed(3) : '',
      mechs,
      m.isRatePredicted ? m.displayRate.toFixed(2) : '',
      m.predP10 !== null ? m.predP10.toFixed(2) : '',
      m.predP90 !== null ? m.predP90.toFixed(2) : '',
      m.gost125Days ?? '',
      m.tempRes !== null ? m.tempRes.toFixed(1) : '',
      m.tempWh !== null ? m.tempWh.toFixed(1) : '',
      row.depth ?? '',
      (m.dataCompletenessPct ?? row.dataCompleteness) ?? '',
      m.similarWells ? m.similarWells.similar_count : '',
      factorsCsv,
      m.recommendation,
    ];
  });
  const csv = '\ufeff' + [header, ...body]
    .map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(';'))
    .join('\n');

  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  a.download = 'реестр_скважин_НКТ.csv';
  a.click();
  URL.revokeObjectURL(a.href);
}

export function exportEngineerReport() {
  if (!state.rows.length) return;
  const total = state.rows.length;
  const counts = { critical: 0, high: 0, medium: 0, low: 0 };
  const dqCounts = new Map();
  let rbiElevCount = 0;

  state.rows.forEach(r => {
    const m = getRowMetrics(r);
    if (counts[m.zone] !== undefined) counts[m.zone] += 1;
    if (m.elevatedByRbi) rbiElevCount += 1;
    m.dataQualityWarnings.forEach(w => dqCounts.set(w, (dqCounts.get(w) || 0) + 1));
  });

  const top20 = [...state.rows]
    .sort((a, b) => (getRowMetrics(a).rank ?? 999999) - (getRowMetrics(b).rank ?? 999999))
    .slice(0, 20);

  const cls = (state.liveMetrics && state.liveMetrics.n_cls >= 2)
    ? state.liveMetrics
    : ((state.modelMetrics && state.modelMetrics.classification) || {});

  const nowStr = new Date().toLocaleString('ru-RU');
  const top20RowsHtml = top20.map(r => {
    const m = getRowMetrics(r);
    const rateTxt = m.isRatePredicted ? `${m.displayRate.toFixed(2)} [${(m.predP10 ?? 0).toFixed(1)}–${(m.predP90 ?? 0).toFixed(1)}]` : '—';
    const gostTxt = m.gost125Days !== null ? `≈ ${m.gost125Days} сут (${m.gost125LossMm} мм)` : '—';
    const simTxt = m.similarWells && m.similarWells.available
      ? `${m.similarWells.similar_count} шт.${m.similarWells.similar_corrosion_rate !== null ? ` (${Math.round(m.similarWells.similar_corrosion_rate * 100)}% корр.)` : ''}`
      : '—';
    return `
      <tr>
        <td><b>#${m.rank}</b></td>
        <td><code>${escapeHtml(r.well)}</code></td>
        <td>${escapeHtml(r.field)}</td>
        <td><b>${m.riskPct ?? '—'}%</b></td>
        <td>${rateTxt}</td>
        <td><span class="tag tag-${m.zone}">${m.statusLabel}${m.elevatedByRbi ? ' (RBI↑)' : ''}</span></td>
        <td>${gostTxt}</td>
        <td>${simTxt}</td>
        <td>${escapeHtml(m.explanation || '—')}</td>
        <td>${escapeHtml(m.recommendation)}</td>
      </tr>
    `;
  }).join('');

  const dqHtml = dqCounts.size
    ? `<ul>${[...dqCounts.entries()].sort((a, b) => b[1] - a[1]).map(([k, cnt]) =>
      `<li><b>${cnt} скв.</b> — ${escapeHtml(DQ_LABELS[k] || k)}</li>`
    ).join('')}</ul>`
    : '<p>Существенных замечаний по качеству входных данных не зафиксировано.</p>';

  const html = `<!doctype html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<title>Аналитический отчёт — Прогнозирование коррозии НКТ</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif; color: #0f172a; margin: 28px; line-height: 1.5; font-size: 12.5px; }
  h1 { font-size: 20px; margin: 0 0 4px; color: #002033; }
  h2 { font-size: 15px; margin: 22px 0 8px; border-bottom: 2px solid #0078d2; padding-bottom: 4px; color: #002033; }
  .meta { color: #475569; font-size: 12px; margin-bottom: 18px; }
  .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 12px 0 18px; }
  .box { border: 1px solid #cbd5e1; border-radius: 6px; padding: 10px 12px; background: #f8fafc; }
  .box strong { display: block; font-size: 20px; margin-top: 2px; }
  table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 11px; }
  th, td { border: 1px solid #cbd5e1; padding: 6px 7px; text-align: left; vertical-align: top; }
  th { background: #f1f5f9; font-weight: 700; }
  .tag { display: inline-block; padding: 2px 6px; border-radius: 4px; font-weight: 700; font-size: 10px; }
  .tag-critical { background: #ffe4e6; color: #be123c; }
  .tag-high { background: #fee2e2; color: #b91c1c; }
  .tag-medium { background: #fef3c7; color: #b45309; }
  .tag-low { background: #dcfce7; color: #15803d; }
  .note { background: #f8fafc; border-left: 3px solid #0078d2; padding: 10px 12px; margin-top: 14px; font-size: 11.5px; }
  .print-btn { float: right; background: #0078d2; color: #fff; border: 0; border-radius: 6px; padding: 8px 14px; cursor: pointer; font-weight: 600; }
  @media print { .print-btn { display: none; } body { margin: 10mm; } }
</style>
</head>
<body>
  <button class="print-btn" onclick="window.print()">Печать / Сохранить в PDF</button>
  <h1>Аналитический отчёт по состоянию и приоритизации проверок НКТ</h1>
  <div class="meta">
    Файл: <b>${escapeHtml(state.fileName || '—')}</b> · Скважин: <b>${total}</b> · Сформирован: <b>${nowStr}</b> · Повышено физическим RBI-слоем: <b>${rbiElevCount}</b>
  </div>

  <h2>1. Распределение фонда по 4 уровням индекса риска / приоритета проверки</h2>
  <div class="grid">
    <div class="box"><span>Критический (1-й приоритет)</span><strong style="color:#be123c">${counts.critical} (${Math.round(counts.critical / total * 100)}%)</strong></div>
    <div class="box"><span>Высокий (2-й приоритет)</span><strong style="color:#b91c1c">${counts.high} (${Math.round(counts.high / total * 100)}%)</strong></div>
    <div class="box"><span>Средний (наблюдение)</span><strong style="color:#b45309">${counts.medium} (${Math.round(counts.medium / total * 100)}%)</strong></div>
    <div class="box"><span>Низкий (штатный контроль)</span><strong style="color:#15803d">${counts.low} (${Math.round(counts.low / total * 100)}%)</strong></div>
  </div>

  <h2>2. Показатели качества модели классификации</h2>
  <p>
    <b>F1-score:</b> ${fmtMetric(cls.f1)} ·
    <b>Recall:</b> ${fmtMetric(cls.recall)} ·
    <b>Precision:</b> ${fmtMetric(cls.precision)} ·
    <b>Specificity:</b> ${fmtMetric(cls.specificity)} ·
    <b>NPV:</b> ${fmtMetric(cls.npv)} ·
    <b>F2-score:</b> ${fmtMetric(cls.f2)} ·
    <b>PR-AUC:</b> ${fmtMetric(cls.pr_auc)}
  </p>

  <h2>3. ТОП-20 критичных скважин и адресные мероприятия</h2>
  <table>
    <thead>
      <tr>
        <th>#</th><th>Скважина</th><th>Месторождение</th><th>Вероятн. коррозии</th>
        <th>Скорость [p10–p90], мм/год</th><th>Уровень риска</th><th>Ориентир ГОСТ 12,5%</th>
        <th>Аналоги (≥70%)</th><th>Ключевые факторы (SHAP)</th><th>Что обследовать</th>
      </tr>
    </thead>
    <tbody>${top20RowsHtml}</tbody>
  </table>

  <h2>4. Аудит качества входных данных (рекомендуемые уточнения)</h2>
  ${dqHtml}

  <div class="note">
    <b>Методологические ограничения и терминология:</b><br>
    1. Разграничиваются три показателя: калиброванная <i>вероятность наличия коррозии</i> (ML), <i>прогнозируемая скорость коррозии</i> (мм/год, условная оценка по случаям сквозного повреждения) и <i>индекс риска / уровень приоритета проверки</i> (4 уровня, объединяющие пороги ML и физический RBI-слой). Без подтверждённой разметки календарных отказов показатель не трактуется как вероятность фактического отказа.<br>
    2. Ориентир <b>12,5% толщины стенки</b> соответствует предельному минусовому допуску по ГОСТ 633-80 и ГОСТ 31446-2017 (ISO 11960 / API 5CT) и используется как консервативный индикатор раннего контроля.<br>
    3. Высокая Specificity/NPV не гарантирует отсутствия отказа на отдельной скважине — окончательное решение принимается инженером-технологом с учётом данных об ингибировании и результатов дефектоскопии.
  </div>
</body>
</html>`;

  const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const win = window.open(url, '_blank');
  if (!win) {
    const a = document.createElement('a');
    a.href = url;
    a.download = 'отчёт_инженера_НКТ.html';
    a.click();
  }
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

export function renderAll() {
  renderStatus();
  renderDevMetrics();
  renderKPIsAndDonut();
  renderAllCharts();
  renderConfusionMatrixCard();
  renderFieldBars('allFieldsBars', 20);
  renderTop20Table();
  renderTable();
}
