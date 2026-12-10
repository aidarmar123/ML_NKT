const state = {
  rows: [],
  fileName: '',
  predictions: new Map(),
  predictionSource: '',
  mode: 'fact', // 'fact' | 'model'
  hasRegression: false,
  elapsedMs: null,
  threshold: null,
  redThreshold: null,
  server: {
    online: false,
    modelLoaded: false,
    regModelLoaded: false,
    threshold: null,
    redThreshold: null,
    error: '',
    regError: ''
  },
  sort: { key: 'rank', dir: 'asc' },
  page: 1,
  pageSize: 50
};

const $ = id => document.getElementById(id);

const ALIASES = {
  well: ['Cкважина', 'Скважина', 'скважина', 'Well', 'well', 'Номер скважины'],
  corrosion: ['Факты выявления коррозии НКТ на скважине', 'Коррозия', 'коррозия'],
  rate: ['Зафиксированная скорость коррозии, мм/год', 'Скорость коррозии', 'скорость коррозии'],
  field: ['Месторождение', 'месторождение'],
  depth: ['Глубина скважины, м', 'Глубина', 'глубина']
};

const RECOMMENDATIONS = {
  critical: 'КРИТИЧЕСКИЙ ПРИОРИТЕТ (P0 / RBI): немедленная проверка ингибирования, герметичности и стали',
  red: 'Срочный осмотр НКТ / усиленное ингибирование',
  yellow: 'Дополнительная диагностика и контроль',
  green: 'Штатный режим эксплуатации',
  unknown: 'Недостаточно данных для оценки'
};

const COF_LABELS = {
  catastrophic: 'Катастроф. (4)',
  high: 'Высокий (3)',
  medium: 'Средний (2)',
  low: 'Низкий (1)'
};

const PAGE_TITLES = {
  overview: 'Обзор и реестр скважин',
  analytics: 'Аналитика по фонду',
  integration: 'Подключение модели и API'
};

/* ---------- Utils ---------- */

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#039;'
  }[ch]));
}

function toNumber(value) {
  if (value === null || value === undefined || value === '') return null;
  const n = Number(String(value).replace(/\s/g, '').replace(',', '.'));
  return Number.isFinite(n) ? n : null;
}

function findColumn(keys, names) {
  const lowerNames = names.map(n => n.toLowerCase().trim());
  return (
    keys.find(k => lowerNames.includes(k.toLowerCase().trim())) ||
    keys.find(k => lowerNames.some(n => k.toLowerCase().includes(n))) ||
    null
  );
}

function getApiBase() {
  const saved = (localStorage.getItem('corrosionApiBase') || '').trim().replace(/\/+$/, '');
  if (saved) return saved;
  if (window.location.protocol.startsWith('http')) {
    return window.location.origin;
  }
  return 'http://127.0.0.1:8000';
}

function setLoading(open, title = 'Идёт расчёт моделью...') {
  $('loadingTitle').textContent = title;
  $('loadingOverlay').classList.toggle('open', open);
}

function showValidationBanner(type, message) {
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

const REQUIRED_CSV_COLS = [
  'Ca2+', 'Mg2+', 'Na+ K+', 'Cl-', 'SO42-', 'HCO3-', 'CO32-',
  'рН воды, ед', 'Cредняя обводненность, %', 'Cредний дебит по жидкости, м3',
  'Температура пластовая, оC', 'Давление на устье, атм', 'Давление пластовое, атм',
  'CО2, мг/л', 'CO2, % мол,', 'Режим работы ЭЦН', 'Диаметр НКТ'
];

function validateTableHeaders(headers) {
  if (!headers || !headers.length) {
    return 'Файл пустой или не содержит заголовков столбцов.';
  }
  const cleanSet = new Set(headers.map(h => String(h).trim()));
  const missing = REQUIRED_CSV_COLS.filter(c => !cleanSet.has(c));
  if (missing.length) {
    return `Ошибка валидации таблицы: отсутствуют обязательные столбцы (${missing.length} шт.): ${missing.join(', ')}`;
  }
  return null;
}


function parseCSV(text) {
  const lines = text.replace(/^\ufeff/, '').split(/\r?\n/).filter(Boolean);
  if (!lines.length) return { headers: [], rows: [] };
  const delimiter = (lines[0].match(/;/g) || []).length > (lines[0].match(/,/g) || []).length ? ';' : ',';

  const parseLine = line => {
    const out = [];
    let cur = '';
    let quoted = false;
    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i];
      if (ch === '"' && line[i + 1] === '"') {
        cur += '"';
        i += 1;
      } else if (ch === '"') {
        quoted = !quoted;
      } else if (ch === delimiter && !quoted) {
        out.push(cur);
        cur = '';
      } else {
        cur += ch;
      }
    }
    out.push(cur);
    return out;
  };

  const headers = parseLine(lines[0]).map(h => h.trim());
  const rows = lines.slice(1).map(line => {
    const vals = parseLine(line);
    return Object.fromEntries(headers.map((h, idx) => [h, vals[idx] ?? '']));
  });

  return { headers, rows };
}

/* ---------- Data & ML_NKT (cls + reg) Contract ---------- */

function normalizeZone(rawZone, predLabel, prob, threshold) {
  if (rawZone !== undefined && rawZone !== null && String(rawZone).trim() !== '') {
    const z = String(rawZone).toLowerCase().trim();
    if (z.includes('crit') || z.includes('крит')) return 'critical';
    if (z.includes('red') || z.includes('красн') || z.includes('высок')) return 'red';
    if (z.includes('yellow') || z.includes('жёлт') || z.includes('желт') || z.includes('средн') || z.includes('вниман')) return 'yellow';
    if (z.includes('green') || z.includes('зел') || z.includes('низк')) return 'green';
  }
  const thr = threshold !== null ? threshold : 0.5;
  if (predLabel === 1 || (prob !== null && prob >= thr)) return 'red';
  if (predLabel === 0 || prob !== null) return 'green';
  return 'unknown';
}

function parseFactorsString(text) {
  if (!text) return [];
  return String(text)
    .split(';')
    .map(s => s.trim())
    .filter(Boolean)
    .map(chunk => {
      const m = chunk.match(/^(.+?)\s*\(([+-]?\d+(?:\.\d+)?)\)$/);
      return m
        ? { feature: m[1].trim(), shap_value: Number(m[2]) }
        : { feature: chunk, shap_value: null };
    });
}

function normalizePrediction(record) {
  const well = record['Cкважина'] ?? record['Скважина'] ?? record.well ?? record.Well;
  if (well === undefined || well === null || String(well).trim() === '') return null;

  let probMl = toNumber(record.prob_corrosion ?? record.corrosion_risk ?? record.probability ?? record.risk);
  if (probMl !== null && probMl > 1) probMl /= 100;
  if (probMl !== null) probMl = Math.max(0, Math.min(1, probMl));

  let adjustedPof = toNumber(record.adjusted_pof_score);
  if (adjustedPof !== null && adjustedPof > 1) adjustedPof /= 100;
  if (adjustedPof !== null) adjustedPof = Math.max(0, Math.min(1, adjustedPof));

  const prob = adjustedPof !== null ? adjustedPof : probMl;

  const predLabel = toNumber(record.pred_label ?? record.label);
  const threshold = toNumber(record.threshold);
  const redThreshold = toNumber(record.red_threshold);
  const rank = toNumber(record.risk_rank ?? record.rank);
  const hasPhysics = Boolean(record.failure_risk_zone || record.physics_status || adjustedPof !== null);
  const mlZone = normalizeZone(record.ml_risk_zone ?? record.risk_zone ?? record.zone, predLabel, probMl, threshold);
  const zone = hasPhysics
    ? normalizeZone(record.failure_risk_zone ?? record.risk_zone, predLabel, prob, threshold)
    : mlZone;
  const explanation = String(record.top_features_explanation ?? '').trim();
  const topFactors = Array.isArray(record.top_factors) && record.top_factors.length
    ? record.top_factors
    : parseFactorsString(explanation);
  const recommendation = String(
    record.engineering_recommendation || record.recommendation || RECOMMENDATIONS[zone] || ''
  ).trim();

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
  const physicsStatus = record.physics_status ? String(record.physics_status).trim() : '';
  const dataQualityWarnings = Array.isArray(record.data_quality_warnings)
    ? record.data_quality_warnings
    : (record.data_quality_warnings ? String(record.data_quality_warnings).split(';').map(s => s.trim()).filter(Boolean) : []);
  const triggeredMechanisms = Array.isArray(record.triggered_mechanisms)
    ? record.triggered_mechanisms
    : (record.triggered_mechanisms
      ? String(record.triggered_mechanisms).split(';').map(s => s.trim()).filter(Boolean).map(code => ({ code, priority: '', summary_ru: code }))
      : []);

  // Regression fields (src/regression/predict.py)
  const predRate = toNumber(record.pred_rate_mm_yr ?? record.pred_corrosion_rate_mm_yr);
  const predP10 = toNumber(record.pred_p10_mm_yr);
  const predP90 = toNumber(record.pred_p90_mm_yr);
  const predictionRegime = record.prediction_regime ? String(record.prediction_regime).trim() : '';
  const rateExplanation = String(record.rate_explanation ?? (predRate !== null ? record.explanation ?? '' : '')).trim();

  return {
    well: String(well).trim(),
    prob,
    probMl,
    adjustedPof,
    hasPhysics,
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
    mlZone,
    predLabel,
    threshold,
    redThreshold,
    rank,
    zone,
    explanation,
    topFactors,
    recommendation,
    predRate,
    predP10,
    predP90,
    predictionRegime,
    rateExplanation
  };
}

function parseLocalRow(row, keys, idx) {
  const wellKey = findColumn(keys, ALIASES.well);
  const corKey = findColumn(keys, ALIASES.corrosion);
  const rateKey = findColumn(keys, ALIASES.rate);
  const fieldKey = findColumn(keys, ALIASES.field);
  const depthKey = findColumn(keys, ALIASES.depth);

  return {
    index: idx,
    well: String(row[wellKey] ?? '—').trim() || '—',
    corrosion: toNumber(row[corKey]),
    rate: toNumber(row[rateKey]),
    field: String(row[fieldKey] ?? '—').trim() || '—',
    depth: toNumber(row[depthKey]),
    prediction: null
  };
}

function getRowMetrics(row) {
  const p = row.prediction;
  const isRatePredicted = Boolean(p && p.predRate !== null);
  const displayRate = isRatePredicted ? p.predRate : null;

  if (p && p.prob !== null) {
    const pct = Math.round(p.prob * 1000) / 10;
    const mlPct = p.probMl !== null ? Math.round(p.probMl * 1000) / 10 : pct;
    const zoneMap = {
      critical: { label: 'Критичная (RBI)', pill: 'pill-critical', riskClass: 'risk-critical', order: 0 },
      red: { label: 'Красная зона', pill: 'pill-red', riskClass: 'risk-red', order: 1 },
      yellow: { label: 'Жёлтая зона', pill: 'pill-yellow', riskClass: 'risk-yellow', order: 2 },
      green: { label: 'Зелёная зона', pill: 'pill-green', riskClass: 'risk-green', order: 3 },
      unknown: { label: 'Нет оценки', pill: 'pill-muted', riskClass: '', order: 4 }
    };
    const z = zoneMap[p.zone] || zoneMap.unknown;
    return {
      riskPct: pct,
      mlRiskPct: mlPct,
      hasPhysics: Boolean(p.hasPhysics),
      physicsDeltaLogit: p.physicsDeltaLogit,
      cofLevel: p.cofLevel || '',
      cofScore: p.cofScore,
      cofDrivers: p.cofDrivers || [],
      riskOverrideApplied: Boolean(p.riskOverrideApplied),
      overrideReason: p.overrideReason || '',
      feco3ProtectionApplied: Boolean(p.feco3ProtectionApplied),
      physicsStatus: p.physicsStatus || '',
      dataQualityWarnings: p.dataQualityWarnings || [],
      triggeredMechanisms: p.triggeredMechanisms || [],
      mlZone: p.mlZone || p.zone,
      zone: p.zone,
      statusLabel: z.label,
      pillClass: z.pill,
      riskClass: z.riskClass,
      zoneOrder: z.order,
      rank: p.rank,
      explanation: p.explanation,
      topFactors: p.topFactors || [],
      recommendation: p.recommendation || RECOMMENDATIONS[p.zone] || RECOMMENDATIONS.unknown,
      threshold: p.threshold,
      redThreshold: p.redThreshold,
      displayRate,
      isRatePredicted,
      predP10: p.predP10,
      predP90: p.predP90,
      predictionRegime: p.predictionRegime,
      rateExplanation: p.rateExplanation,
      isModel: true
    };
  }

  // Fallback fact/demo mode
  const base = {
    mlRiskPct: null,
    hasPhysics: false,
    physicsDeltaLogit: null,
    cofLevel: '',
    cofScore: null,
    cofDrivers: [],
    riskOverrideApplied: false,
    overrideReason: '',
    feco3ProtectionApplied: false,
    physicsStatus: '',
    dataQualityWarnings: [],
    triggeredMechanisms: [],
    mlZone: 'unknown',
    rank: null,
    explanation: '',
    topFactors: [],
    threshold: null,
    redThreshold: null,
    displayRate,
    isRatePredicted,
    predP10: p?.predP10 ?? null,
    predP90: p?.predP90 ?? null,
    predictionRegime: p?.predictionRegime ?? '',
    rateExplanation: p?.rateExplanation ?? '',
    isModel: false
  };

  if (row.corrosion === 1) {
    return {
      ...base,
      riskPct: Math.min(98, Math.max(65, Math.round((row.rate || 4) * 7 + 65))),
      zone: 'red',
      statusLabel: 'Коррозия выявлена',
      pillClass: 'pill-red',
      riskClass: 'risk-red',
      zoneOrder: 1,
      recommendation: RECOMMENDATIONS.red
    };
  }
  if (row.corrosion === 0) {
    return {
      ...base,
      riskPct: Math.max(4, Math.round((row.rate || 0) * 4 + 7)),
      zone: 'green',
      statusLabel: 'Не зафиксирована',
      pillClass: 'pill-green',
      riskClass: 'risk-green',
      zoneOrder: 3,
      recommendation: RECOMMENDATIONS.green
    };
  }
  return {
    ...base,
    riskPct: null,
    zone: 'unknown',
    statusLabel: 'Нет данных',
    pillClass: 'pill-muted',
    riskClass: '',
    zoneOrder: 4,
    recommendation: RECOMMENDATIONS.unknown
  };
}

function mergePredictions() {
  let matchedCls = 0;
  let matchedReg = 0;
  state.rows.forEach(row => {
    const pred = state.predictions.get(row.well) || null;
    row.prediction = pred;
    if (pred && pred.prob !== null) matchedCls += 1;
    if (pred && pred.predRate !== null) matchedReg += 1;
  });
  state.mode = matchedCls > 0 ? 'model' : 'fact';
  state.hasRegression = matchedReg > 0;
}

function applyManualPredictions(records, sourceName) {
  const next = new Map(state.predictions);
  records.map(normalizePrediction).filter(Boolean).forEach(p => {
    const prev = next.get(p.well);
    if (prev) {
      next.set(p.well, {
        ...prev,
        ...Object.fromEntries(Object.entries(p).filter(([, v]) => v !== null && v !== '' && !(Array.isArray(v) && !v.length)))
      });
    } else {
      next.set(p.well, p);
    }
  });
  state.predictions = next;
  state.predictionSource = sourceName;
  state.elapsedMs = null;
  mergePredictions();
  state.page = 1;
  renderAll();
}

/* ---------- Server Communication ---------- */

async function checkServerHealth() {
  const base = getApiBase();
  try {
    const res = await fetch(`${base}/health`, { method: 'GET' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.server = {
      online: true,
      modelLoaded: Boolean(data.model_loaded),
      regModelLoaded: Boolean(data.reg_model_loaded),
      threshold: data.threshold ?? null,
      redThreshold: data.red_threshold ?? null,
      error: data.error || '',
      regError: data.reg_error || ''
    };
  } catch (err) {
    state.server = {
      online: false,
      modelLoaded: false,
      regModelLoaded: false,
      threshold: null,
      redThreshold: null,
      error: err.message,
      regError: ''
    };
  }
  renderStatus();
  return state.server;
}

async function uploadFileToServer(file) {
  const base = getApiBase();
  const formData = new FormData();
  formData.append('file', file);

  setLoading(true, `Анализ файла ${file.name}...`);
  try {
    const res = await fetch(`${base}/predict`, {
      method: 'POST',
      body: formData
    });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(payload.detail || `Сервер вернул ошибку ${res.status}`);
    }

    const preds = Array.isArray(payload.predictions) ? payload.predictions : [];
    state.fileName = file.name;
    state.predictionSource = `FastAPI (${base})`;
    state.mode = 'model';
    state.hasRegression = Boolean(payload.reg_model_loaded);
    state.elapsedMs = payload.elapsed_ms ?? null;
    state.threshold = payload.threshold ?? null;
    state.redThreshold = payload.red_threshold ?? null;
    state.page = 1;

    state.rows = preds.map((rec, idx) => {
      const norm = normalizePrediction(rec);
      return {
        index: idx,
        well: norm ? norm.well : `row_${idx}`,
        corrosion: toNumber(rec.fact_corrosion),
        rate: toNumber(rec.rate),
        field: String(rec.field ?? '—').trim() || '—',
        depth: toNumber(rec.depth),
        prediction: norm
      };
    });

    if (Array.isArray(payload.warnings) && payload.warnings.length) {
      showValidationBanner('warn', 'Предупреждения валидации:\n• ' + payload.warnings.join('\n• '));
    } else {
      showValidationBanner(null, '');
    }
    populateFieldFilter();
    renderAll();
  } finally {
    setLoading(false);
  }
}

async function loadFileLocally(file) {
  let headers = [];
  let rawRows = [];
  if (file.name.toLowerCase().endsWith('.csv')) {
    const parsed = parseCSV(await file.text());
    headers = parsed.headers;
    rawRows = parsed.rows;
  } else {
    if (typeof XLSX === 'undefined') throw new Error('Библиотека SheetJS (XLSX) не загружена');
    const wb = XLSX.read(await file.arrayBuffer(), { type: 'array' });
    const sheet = wb.Sheets[wb.SheetNames[0]];
    rawRows = XLSX.utils.sheet_to_json(sheet, { defval: '' });
    headers = rawRows.length ? Object.keys(rawRows[0]) : [];
  }

  const valErr = validateTableHeaders(headers);
  if (valErr) throw new Error(valErr);
  showValidationBanner(null, '');
  state.fileName = file.name;
  state.elapsedMs = null;
  state.rows = rawRows
    .map((r, i) => parseLocalRow(r, headers, i))
    .filter(r => r.well !== '—' || r.field !== '—');
  state.page = 1;

  populateFieldFilter();
  mergePredictions();
  renderAll();
}

/* ---------- Rendering ---------- */

function populateFieldFilter() {
  const select = $('fieldFilter');
  const fields = [...new Set(state.rows.map(r => r.field).filter(f => f && f !== '—'))].sort();
  select.innerHTML = '<option value="all">Все месторождения</option>' +
    fields.map(f => `<option value="${escapeHtml(f)}">${escapeHtml(f)}</option>`).join('');
}

function renderStatus() {
  const isModel = state.mode === 'model';
  const srv = state.server;

  if (srv.online && srv.modelLoaded) {
    $('modelStatusDot').className = 'dot dot-green';
    $('modelStatusTitle').textContent = srv.regModelLoaded
      ? 'Модели: риск + скорость'
      : 'Модель риска активна';
    const thrText = srv.threshold !== null
      ? `Пороги: жёлт. ${Math.round(srv.threshold * 100)}% / красн. ${Math.round((srv.redThreshold ?? srv.threshold) * 100)}%`
      : 'FastAPI готов к расчёту.';
    $('modelStatusDesc').textContent = srv.regModelLoaded
      ? `${thrText} · Регрессия скорости подключена.`
      : `${thrText} · Регрессия не загружена.`;
  } else if (srv.online && !srv.modelLoaded) {
    $('modelStatusDot').className = 'dot dot-warn';
    $('modelStatusTitle').textContent = 'Сервер без модели';
    $('modelStatusDesc').textContent = srv.error || 'Положите model.joblib в artifacts/model.joblib.';
  } else {
    $('modelStatusDot').className = `dot ${isModel ? 'dot-green' : 'dot-warn'}`;
    $('modelStatusTitle').textContent = isModel ? 'Прогнозы из файла' : 'Офлайн-режим (без API)';
    $('modelStatusDesc').textContent = isModel
      ? `Источник: ${state.predictionSource}`
      : 'Запустите start_demo.bat для авторасчёта или загрузите CSV/JSON прогнозов.';
  }

  const badge = $('modeBadge');
  const hasPhys = state.rows.some(r => r.prediction && r.prediction.hasPhysics);
  badge.textContent = isModel
    ? (hasPhys
      ? (state.hasRegression ? 'ML_NKT + Физика RBI + Скорость' : 'ML_NKT + Физика RBI')
      : (state.hasRegression ? 'ML_NKT: риск + скорость' : 'Прогноз ML_NKT'))
    : 'Факт / Демо';
  badge.className = `badge ${isModel ? 'badge-model' : ''}`;

  $('donutSub').textContent = isModel
    ? `По зонам риска модели (${state.predictionSource})`
    : 'По фактическому столбцу коррозии из файла';

  $('tableNotice').textContent = isModel
    ? `Расчёт модели${state.elapsedMs ? ` за ${state.elapsedMs} мс` : ''}. Кликните по строке для карточки скважины и рекомендаций.`
    : 'Офлайн-режим: риск показан демонстрационно. Кликните по строке для подробностей.';

  $('fileMeta').textContent = state.fileName
    ? `${state.fileName} · ${state.rows.length} скважин${state.elapsedMs ? ` · расчёт ${state.elapsedMs} мс` : ''}`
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

  const urgentTotal = critical + red;
  const avgRate = rates.length ? (rates.reduce((a, b) => a + b, 0) / rates.length) : null;
  const isModel = state.mode === 'model';

  $('kpiTotal').textContent = total || '—';
  $('kpiSourceBadge').textContent = total ? (isModel ? 'Оценено ML + RBI' : 'Фактические данные') : 'Ожидание файла';

  $('kpiHighLabel').textContent = isModel ? 'Критичная + Красная (RBI)' : 'Коррозия зафиксирована';
  $('kpiHigh').textContent = total ? urgentTotal : '—';
  $('kpiHighShare').textContent = total
    ? `${Math.round((urgentTotal / total) * 100)}% от фонда${critical ? ` · ${critical} крит.` : ''}`
    : 'Нет данных';

  $('kpiMedium').textContent = total ? yellow : '—';
  $('kpiMediumSub').textContent = isModel ? `${Math.round((yellow / (total || 1)) * 100)}% от фонда` : 'Появится с моделью';

  $('kpiRateLabel').textContent = 'Скорость коррозии (ML)';
  $('kpiAvgRate').textContent = (state.hasRegression && avgRate !== null) ? avgRate.toFixed(2) : '—';
  $('kpiRateSub').textContent = state.hasRegression ? 'ср. прогноз, мм/год' : 'Модель регрессии не активна';

  $('donutTotal').textContent = total || '—';
  $('legRedName').textContent = isModel ? 'Красная зона' : 'Коррозия выявлена';
  $('legGreenName').textContent = isModel ? 'Зелёная зона' : 'Не зафиксирована';
  $('legCriticalVal').textContent = total ? critical : '—';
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
      var(--critical) 0deg ${deg0}deg,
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
  if (!state.rows.length) {
    container.innerHTML = '<div class="empty-mini">Загрузите CSV или XLSX для расчёта по месторождениям</div>';
    return;
  }

  const map = new Map();
  state.rows.forEach(row => {
    const f = row.field || '—';
    if (!map.has(f)) map.set(f, { field: f, total: 0, red: 0 });
    const item = map.get(f);
    item.total += 1;
    const z = getRowMetrics(row).zone;
    if (z === 'red' || z === 'critical') item.red += 1;
  });

  const sorted = [...map.values()]
    .sort((a, b) => (b.red / b.total) - (a.red / a.total) || b.red - a.red)
    .slice(0, limit);

  container.innerHTML = sorted.map(item => {
    const pct = Math.round((item.red / item.total) * 100);
    const fillClass = pct >= 40 ? 'fill-red' : pct >= 20 ? 'fill-yellow' : 'fill-green';
    return `
      <div class="bar-row">
        <span class="bar-label" title="${escapeHtml(item.field)}">${escapeHtml(item.field)}</span>
        <div class="bar-track"><div class="bar-fill ${fillClass}" style="width: ${pct}%"></div></div>
        <span class="bar-val mono">${item.red}/${item.total} (${pct}%)</span>
      </div>
    `;
  }).join('');
}

function renderTopWellsBars() {
  const container = $('topWellsBars');
  if (!state.rows.length) {
    container.innerHTML = '<div class="empty-mini">Нет загруженных данных</div>';
    return;
  }

  const top = [...state.rows]
    .map(row => ({ row, m: getRowMetrics(row) }))
    .filter(x => x.m.riskPct !== null)
    .sort((a, b) => (b.m.riskPct ?? -1) - (a.m.riskPct ?? -1))
    .slice(0, 10);

  if (!top.length) {
    container.innerHTML = '<div class="empty-mini">Нет оценок риска для построения графика</div>';
    return;
  }

  container.innerHTML = top.map(({ row, m }) => {
    const fillClass = m.zone === 'critical' ? 'fill-critical' : m.zone === 'red' ? 'fill-red' : m.zone === 'yellow' ? 'fill-yellow' : 'fill-green';
    return `
      <div class="bar-row">
        <span class="bar-label mono">${escapeHtml(row.well)}</span>
        <div class="bar-track"><div class="bar-fill ${fillClass}" style="width: ${Math.min(100, m.riskPct)}%"></div></div>
        <span class="bar-val mono">${m.riskPct}%</span>
      </div>
    `;
  }).join('');
}

function getFilteredSortedRows() {
  const q = $('searchInput').value.trim().toLowerCase();
  const zone = $('zoneFilter').value;
  const field = $('fieldFilter').value;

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
    let va;
    let vb;

    switch (key) {
      case 'rank':
        va = ma.rank ?? (ma.riskPct !== null ? 100000 - ma.riskPct : 999999);
        vb = mb.rank ?? (mb.riskPct !== null ? 100000 - mb.riskPct : 999999);
        return (va - vb) * mult;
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

  return filtered;
}

function renderTable() {
  const rows = getFilteredSortedRows();
  const totalPages = Math.max(1, Math.ceil(rows.length / state.pageSize));
  if (state.page > totalPages) state.page = totalPages;

  $('rowCount').textContent = `${rows.length} из ${state.rows.length}`;

  if (!rows.length) {
    $('tableBody').innerHTML = `
      <tr>
        <td colspan="8" class="empty-cell">
          ${state.rows.length ? 'По заданным фильтрам ничего не найдено' : 'Загрузите сырой <b>Данные.xlsx</b> или <b>.csv</b> для анализа и расчёта рисков'}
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

    let rateHtml = '—';
    if (m.isRatePredicted) {
      const rangeStr = (m.predP10 !== null && m.predP90 !== null)
        ? ` <span style="color:var(--text-muted);font-size:10px">[${m.predP10.toFixed(1)}–${m.predP90.toFixed(1)}]</span>`
        : '';
      rateHtml = `${m.displayRate.toFixed(2)}${rangeStr}`;
    }

    const physTag = m.riskOverrideApplied
      ? ' <span class="pill pill-critical" title="Сработал P0 Safety Override">P0</span>'
      : (m.cofLevel === 'catastrophic' || m.cofLevel === 'high'
        ? ` <span class="pill pill-muted" title="Тяжесть последствий (CoF)">CoF:${m.cofScore ?? ''}</span>`
        : '');
    const factorsStr = m.triggeredMechanisms.length
      ? `${m.triggeredMechanisms.map(tm => tm.code).join(', ')} · ${m.explanation || ''}`
      : (m.explanation || '—');

    return `
      <tr data-row-index="${row.index}">
        <td class="mono">${rankStr}</td>
        <td class="well-id mono">${escapeHtml(row.well)}</td>
        <td class="mono risk-val ${m.riskClass}">${riskStr}</td>
        <td><span class="pill ${m.pillClass}">${m.statusLabel}</span>${physTag}</td>
        <td class="mono">${rateHtml}</td>
        <td>${escapeHtml(row.field)}</td>
        <td class="mono">${depthStr}</td>
        <td class="factors-cell" title="${escapeHtml(factorsStr)}">${escapeHtml(factorsStr)}</td>
      </tr>
    `;
  }).join('');

  document.querySelectorAll('.data-table th.sortable').forEach(th => {
    const ind = th.querySelector('.sort-ind');
    if (th.dataset.sort === state.sort.key) {
      ind.textContent = state.sort.dir === 'asc' ? '▲' : '▼';
    } else {
      ind.textContent = '';
    }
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
      const valStr = val === null || val === undefined ? '' : ` <b class="mono">${val >= 0 ? '+' : ''}${val.toFixed(3)}</b>`;
      return `<span class="factor-chip ${cls}">${escapeHtml(f.feature)}${valStr}</span>`;
    }).join('')}</div>`;
  }
  return `<p>${escapeHtml(rawExplanation || 'Объяснение факторов появится после расчёта моделью ML_NKT.')}</p>`;
}

function openWellModal(rowIndex) {
  const row = state.rows.find(r => r.index === Number(rowIndex));
  if (!row) return;
  const m = getRowMetrics(row);

  const predRateBlock = m.isRatePredicted
    ? `${m.displayRate.toFixed(2)} мм/год` +
      (m.predP10 !== null && m.predP90 !== null ? ` (${m.predP10.toFixed(2)}–${m.predP90.toFixed(2)})` : '')
    : 'не рассчитан';

  const rateExplHtml = m.rateExplanation
    ? `<div class="rec-box"><span>Пояснение модели скорости (${escapeHtml(m.predictionRegime || 'regression')})</span><p style="margin:0;font-size:12px">${escapeHtml(m.rateExplanation)}</p></div>`
    : '';

  const physMechsHtml = m.hasPhysics
    ? `<div class="detail-explanation">
        <span>Физический слой RBI (${escapeHtml(m.physicsStatus || 'active')} · CoF: ${escapeHtml(COF_LABELS[m.cofLevel] || m.cofLevel || '—')}${m.physicsDeltaLogit !== null ? ` · Δlogit: ${m.physicsDeltaLogit >= 0 ? '+' : ''}${m.physicsDeltaLogit.toFixed(2)}` : ''})</span>
        ${m.triggeredMechanisms.length
          ? `<div class="factor-chips">${m.triggeredMechanisms.map(tm => {
              const cls = tm.effect === 'dampen_pof' ? 'neg' : (tm.priority === 'P0' || tm.effect === 'increase_pof' ? 'pos' : '');
              return `<span class="factor-chip ${cls}" title="${escapeHtml(tm.summary_ru || tm.code)}">${escapeHtml(tm.priority ? `[${tm.priority}] ` : '')}${escapeHtml(tm.summary_ru || tm.code)}</span>`;
            }).join('')}</div>`
          : '<p style="margin:4px 0 0;font-size:12px;color:var(--text-muted)">Специальные физические барьеры (P0/P1/P2) не активированы.</p>'}
        ${m.dataQualityWarnings.length
          ? `<p style="margin:6px 0 0;font-size:11px;color:var(--text-muted)">Замечания по данным: ${escapeHtml(m.dataQualityWarnings.join(', '))}</p>`
          : ''}
      </div>`
    : '';

  const riskDetailStr = m.hasPhysics && m.mlRiskPct !== null && m.mlRiskPct !== m.riskPct
    ? `${m.riskPct}% <span style="font-size:11px;color:var(--text-muted)">(ML: ${m.mlRiskPct}%)</span>`
    : (m.riskPct !== null ? `${m.riskPct}%` : '—');

  $('modalWellTitle').textContent = `Скважина ${row.well}`;
  $('modalWellBody').innerHTML = `
    <div class="detail-grid">
      <div class="detail-item">
        <span>Месторождение</span>
        <strong>${escapeHtml(row.field)}</strong>
      </div>
      <div class="detail-item">
        <span>Зона отказа (RBI)</span>
        <strong><span class="pill ${m.pillClass}">${m.statusLabel}</span></strong>
      </div>
      <div class="detail-item">
        <span>Риск ${m.hasPhysics ? '(RBI / ML)' : (m.isModel ? '(модель)' : '(демо)')}</span>
        <strong class="mono ${m.riskClass}">${riskDetailStr}</strong>
      </div>
      <div class="detail-item">
        <span>Приоритет / CoF</span>
        <strong class="mono">${m.rank !== null ? '#' + m.rank : '—'}${m.cofLevel ? ' · ' + escapeHtml(COF_LABELS[m.cofLevel] || m.cofLevel) : ''}</strong>
      </div>
      <div class="detail-item">
        <span>Прогноз скорости (p10–p90)</span>
        <strong class="mono">${predRateBlock}</strong>
      </div>
      <div class="detail-item">
        <span>Факт. скорость / Глубина</span>
        <strong class="mono">${row.rate !== null ? row.rate.toFixed(2) + ' мм/год' : 'н/д'} · ${row.depth !== null ? row.depth.toLocaleString('ru-RU') + ' м' : '—'}</strong>
      </div>
    </div>
    ${physMechsHtml}
    <div class="detail-explanation">
      <span>Ключевые факторы ML (SHAP)</span>
      ${renderFactorChipsHtml(m.topFactors, m.explanation)}
    </div>
    ${rateExplHtml}
    <div class="rec-box">
      <span>Инженерная рекомендация</span>
      <strong>${escapeHtml(m.recommendation)}</strong>
    </div>
  `;
  $('wellModal').classList.add('open');
}

function renderAll() {
  renderStatus();
  renderKPIsAndDonut();
  renderFieldBars('fieldMiniBars', 5);
  renderFieldBars('allFieldsBars', 20);
  renderTopWellsBars();
  renderTable();
}

/* ---------- Events ---------- */

$('mainNav').addEventListener('click', e => {
  const btn = e.target.closest('.nav-btn');
  if (!btn) return;
  const viewId = btn.dataset.view;
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.toggle('active', b === btn));
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === `view-${viewId}`));
  $('pageTitle').textContent = PAGE_TITLES[viewId] || 'КоррАналитика';
});

function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('theme', theme);
  $('themeToggle').textContent = theme === 'dark' ? '☀ Светлая' : '☾ Тёмная';
}

applyTheme(localStorage.getItem('theme') || 'dark');
$('themeToggle').addEventListener('click', () => {
  const cur = document.documentElement.getAttribute('data-theme');
  applyTheme(cur === 'dark' ? 'light' : 'dark');
});

$('fileInput').addEventListener('change', async e => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    await checkServerHealth();
    if (state.server.online && state.server.modelLoaded) {
      await uploadFileToServer(file);
    } else {
      await loadFileLocally(file);
    }
  } catch (err) {
    showValidationBanner('error', err.message);
  }
  e.target.value = '';
});

$('validationClose')?.addEventListener('click', () => showValidationBanner(null, ''));

$('searchInput').addEventListener('input', () => { state.page = 1; renderTable(); });
$('zoneFilter').addEventListener('change', () => { state.page = 1; renderTable(); });
$('fieldFilter').addEventListener('change', () => { state.page = 1; renderTable(); });

document.querySelectorAll('.data-table th.sortable').forEach(th => {
  th.addEventListener('click', () => {
    const key = th.dataset.sort;
    if (state.sort.key === key) {
      state.sort.dir = state.sort.dir === 'asc' ? 'desc' : 'asc';
    } else {
      state.sort.key = key;
      state.sort.dir = key === 'risk' || key === 'rate' ? 'desc' : 'asc';
    }
    renderTable();
  });
});

$('tableBody').addEventListener('click', e => {
  const tr = e.target.closest('tr[data-row-index]');
  if (tr) openWellModal(tr.dataset.rowIndex);
});

$('modalClose').addEventListener('click', () => $('wellModal').classList.remove('open'));
$('wellModal').addEventListener('click', e => {
  if (e.target.id === 'wellModal') $('wellModal').classList.remove('open');
});

$('exportBtn').addEventListener('click', () => {
  const rows = getFilteredSortedRows();
  if (!rows.length) return;
  const header = [
    'Приоритет', 'Скважина', 'Риск RBI, %', 'Риск ML, %', 'Зона RBI', 'CoF',
    'Прогноз скорости, мм/год', 'p10, мм/год', 'p90, мм/год',
    'Факт. скорость, мм/год', 'Месторождение', 'Глубина, м',
    'Физические механизмы', 'Факторы ML', 'Рекомендация'
  ];
  const body = rows.map(row => {
    const m = getRowMetrics(row);
    return [
      m.rank ?? '',
      row.well,
      m.riskPct ?? '',
      m.mlRiskPct ?? '',
      m.statusLabel,
      m.cofLevel || '',
      m.isRatePredicted ? m.displayRate.toFixed(2) : '',
      m.predP10 !== null ? m.predP10.toFixed(2) : '',
      m.predP90 !== null ? m.predP90.toFixed(2) : '',
      row.rate ?? '',
      row.field,
      row.depth ?? '',
      m.triggeredMechanisms.map(tm => tm.code).join('; '),
      m.explanation,
      m.recommendation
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
});

// Integration / API settings
$('apiUrlInput').value = localStorage.getItem('corrosionApiBase') || getApiBase();

$('saveApiBtn').addEventListener('click', async () => {
  const url = $('apiUrlInput').value.trim().replace(/\/+$/, '');
  if (url) localStorage.setItem('corrosionApiBase', url);
  else localStorage.removeItem('corrosionApiBase');
  const srv = await checkServerHealth();
  $('apiFeedback').textContent = srv.online
    ? (srv.modelLoaded ? `Подключено (риск: да, скорость: ${srv.regModelLoaded ? 'да' : 'нет'}).` : `Сервер онлайн, но модель не загружена (${srv.error}).`)
    : `Сервер недоступен (${srv.error}).`;
});

$('checkApiBtn').addEventListener('click', async () => {
  $('apiFeedback').textContent = 'Проверка...';
  const srv = await checkServerHealth();
  $('apiFeedback').textContent = srv.online
    ? `Онлайн · классификация: ${srv.modelLoaded ? 'ОК' : 'нет'} · регрессия: ${srv.regModelLoaded ? 'ОК' : 'нет'}`
    : `Нет связи с сервером (${srv.error}).`;
});

$('reloadModelBtn').addEventListener('click', async () => {
  $('apiFeedback').textContent = 'Перезагрузка моделей...';
  try {
    const res = await fetch(`${getApiBase()}/reload-model`, { method: 'POST' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    await checkServerHealth();
    $('apiFeedback').textContent = `Готово · классификация: ${state.server.modelLoaded ? 'ОК' : 'нет'} · регрессия: ${state.server.regModelLoaded ? 'ОК' : 'нет'}`;
  } catch (err) {
    $('apiFeedback').textContent = `Ошибка: ${err.message}`;
  }
});

// Initial
renderAll();
checkServerHealth();
