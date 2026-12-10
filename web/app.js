const state = {
  rows: [],
  fileName: '',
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

const RECOMMENDATIONS = {
  red: 'Срочный осмотр НКТ / усиленное ингибирование',
  yellow: 'Дополнительная диагностика и контроль',
  green: 'Штатный режим эксплуатации',
  unknown: 'Недостаточно данных для оценки'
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

/* ---------- ML_NKT (cls + reg) Contract ---------- */

function normalizeZone(rawZone, predLabel, prob, threshold) {
  if (rawZone !== undefined && rawZone !== null && String(rawZone).trim() !== '') {
    const z = String(rawZone).toLowerCase().trim();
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

  let prob = toNumber(record.prob_corrosion ?? record.corrosion_risk ?? record.probability ?? record.risk);
  if (prob !== null && prob > 1) prob /= 100;
  if (prob !== null) prob = Math.max(0, Math.min(1, prob));

  const predLabel = toNumber(record.pred_label ?? record.label);
  const threshold = toNumber(record.threshold);
  const redThreshold = toNumber(record.red_threshold);
  const rank = toNumber(record.risk_rank ?? record.rank);
  const zone = normalizeZone(record.risk_zone ?? record.zone, predLabel, prob, threshold);
  const explanation = String(record.top_features_explanation ?? '').trim();
  const topFactors = Array.isArray(record.top_factors) && record.top_factors.length
    ? record.top_factors
    : parseFactorsString(explanation);
  const recommendation = String(record.recommendation || RECOMMENDATIONS[zone] || '').trim();

  // Regression fields (src/regression/predict.py)
  const predRate = toNumber(record.pred_rate_mm_yr ?? record.pred_corrosion_rate_mm_yr);
  const predP10 = toNumber(record.pred_p10_mm_yr);
  const predP90 = toNumber(record.pred_p90_mm_yr);
  const predictionRegime = record.prediction_regime ? String(record.prediction_regime).trim() : '';
  const rateExplanation = String(record.rate_explanation ?? (predRate !== null ? record.explanation ?? '' : '')).trim();

  return {
    well: String(well).trim(),
    prob,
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

function getRowMetrics(row) {
  const p = row.prediction;
  const isRatePredicted = Boolean(p && p.predRate !== null);
  const displayRate = isRatePredicted ? p.predRate : null;

  const pct = p && p.prob !== null ? Math.round(p.prob * 1000) / 10 : null;
  const zone = p ? p.zone : 'unknown';
  const zoneMap = {
    red: { label: 'Красная зона', pill: 'pill-red', riskClass: 'risk-red', order: 1 },
    yellow: { label: 'Жёлтая зона', pill: 'pill-yellow', riskClass: 'risk-yellow', order: 2 },
    green: { label: 'Зелёная зона', pill: 'pill-green', riskClass: 'risk-green', order: 3 },
    unknown: { label: 'Нет оценки', pill: 'pill-muted', riskClass: '', order: 4 }
  };
  const z = zoneMap[zone] || zoneMap.unknown;

  return {
    riskPct: pct,
    zone,
    statusLabel: z.label,
    pillClass: z.pill,
    riskClass: z.riskClass,
    zoneOrder: z.order,
    rank: p ? p.rank : null,
    explanation: p ? p.explanation : '',
    topFactors: p ? (p.topFactors || []) : [],
    recommendation: (p && p.recommendation) || RECOMMENDATIONS[zone] || RECOMMENDATIONS.unknown,
    threshold: p ? p.threshold : null,
    redThreshold: p ? p.redThreshold : null,
    displayRate,
    isRatePredicted,
    predP10: p ? p.predP10 : null,
    predP90: p ? p.predP90 : null,
    predictionRegime: p ? p.predictionRegime : '',
    rateExplanation: p ? p.rateExplanation : ''
  };
}

/* ---------- Server Communication (ML Only) ---------- */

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

/* ---------- Rendering ---------- */

function populateFieldFilter() {
  const select = $('fieldFilter');
  const fields = [...new Set(state.rows.map(r => r.field).filter(f => f && f !== '—'))].sort();
  select.innerHTML = '<option value="all">Все месторождения</option>' +
    fields.map(f => `<option value="${escapeHtml(f)}">${escapeHtml(f)}</option>`).join('');
}

function renderStatus() {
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
      : `${thrText} · Регрессия скорости не загружена.`;
  } else if (srv.online && !srv.modelLoaded) {
    $('modelStatusDot').className = 'dot dot-red';
    $('modelStatusTitle').textContent = 'Модель не загружена';
    $('modelStatusDesc').textContent = srv.error || 'Поместите model.joblib в artifacts/model.joblib.';
  } else {
    $('modelStatusDot').className = 'dot dot-red';
    $('modelStatusTitle').textContent = 'Нет связи с сервером';
    $('modelStatusDesc').textContent = 'Запустите start_demo.bat для подключения к ML-модели.';
  }

  const badge = $('modeBadge');
  badge.textContent = state.hasRegression ? 'ML_NKT: риск + скорость' : 'Модель ML_NKT';
  badge.className = 'badge badge-model';

  $('donutSub').textContent = 'По зонам риска модели ML_NKT';

  $('tableNotice').textContent = state.elapsedMs
    ? `Расчёт модели выполнен за ${state.elapsedMs} мс. Кликните по строке для карточки скважины и рекомендаций.`
    : 'Кликните по строке для открытия карточки скважины и рекомендаций.';

  $('fileMeta').textContent = state.fileName
    ? `${state.fileName} · ${state.rows.length} скважин${state.elapsedMs ? ` · расчёт ${state.elapsedMs} мс` : ''}`
    : 'Файл данных не загружен';

  $('exportBtn').disabled = state.rows.length === 0;
}

function renderKPIsAndDonut() {
  const total = state.rows.length;
  let red = 0;
  let yellow = 0;
  let green = 0;
  let unknown = 0;
  const rates = [];

  state.rows.forEach(row => {
    const m = getRowMetrics(row);
    if (m.zone === 'red') red += 1;
    else if (m.zone === 'yellow') yellow += 1;
    else if (m.zone === 'green') green += 1;
    else unknown += 1;
    if (m.displayRate !== null) rates.push(m.displayRate);
  });

  const avgRate = rates.length ? (rates.reduce((a, b) => a + b, 0) / rates.length) : null;

  $('kpiTotal').textContent = total || '—';
  $('kpiSourceBadge').textContent = total ? 'Оценено моделью ML' : 'Ожидание файла';

  $('kpiHighLabel').textContent = 'Красная зона (высокий риск)';
  $('kpiHigh').textContent = total ? red : '—';
  $('kpiHighShare').textContent = total ? `${Math.round((red / total) * 100)}% от фонда` : 'Нет данных';

  $('kpiMedium').textContent = total ? yellow : '—';
  $('kpiMediumSub').textContent = total ? `${Math.round((yellow / total) * 100)}% от фонда` : 'Нет данных';

  $('kpiRateLabel').textContent = 'Скорость коррозии (ML)';
  $('kpiAvgRate').textContent = (state.hasRegression && avgRate !== null) ? avgRate.toFixed(2) : '—';
  $('kpiRateSub').textContent = state.hasRegression ? 'ср. прогноз, мм/год' : 'Модель регрессии не активна';

  $('donutTotal').textContent = total || '—';
  $('legRedName').textContent = 'Красная зона';
  $('legGreenName').textContent = 'Зелёная зона';
  $('legRedVal').textContent = total ? red : '—';
  $('legYellowVal').textContent = total ? yellow : '—';
  $('legGreenVal').textContent = total ? green : '—';
  $('legUnknownVal').textContent = total ? unknown : '—';

  if (total > 0) {
    const deg1 = (red / total) * 360;
    const deg2 = deg1 + (yellow / total) * 360;
    const deg3 = deg2 + (green / total) * 360;
    $('donutChart').style.background = `conic-gradient(
      var(--red) 0deg ${deg1}deg,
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
    if (getRowMetrics(row).zone === 'red') item.red += 1;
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
    const fillClass = m.zone === 'red' ? 'fill-red' : m.zone === 'yellow' ? 'fill-yellow' : 'fill-green';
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
    const factorsStr = m.explanation || '—';

    let rateHtml = '—';
    if (m.isRatePredicted) {
      const rangeStr = (m.predP10 !== null && m.predP90 !== null)
        ? ` <span style="color:var(--text-muted);font-size:10px">[${m.predP10.toFixed(1)}–${m.predP90.toFixed(1)}]</span>`
        : '';
      rateHtml = `${m.displayRate.toFixed(2)}${rangeStr}`;
    }

    return `
      <tr data-row-index="${row.index}">
        <td class="mono">${rankStr}</td>
        <td class="well-id mono">${escapeHtml(row.well)}</td>
        <td class="mono risk-val ${m.riskClass}">${riskStr}</td>
        <td><span class="pill ${m.pillClass}">${m.statusLabel}</span></td>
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
  return `<p>${escapeHtml(rawExplanation || '—')}</p>`;
}

function openWellModal(rowIndex) {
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

  $('modalWellTitle').textContent = `Скважина ${row.well}`;
  $('modalWellBody').innerHTML = `
    <div class="detail-grid">
      <div class="detail-item">
        <span>Месторождение</span>
        <strong>${escapeHtml(row.field)}</strong>
      </div>
      <div class="detail-item">
        <span>Статус / Зона</span>
        <strong><span class="pill ${m.pillClass}">${m.statusLabel}</span></strong>
      </div>
      <div class="detail-item">
        <span>Риск коррозии (ML)</span>
        <strong class="mono ${m.riskClass}">${m.riskPct !== null ? m.riskPct + '%' : '—'}</strong>
      </div>
      <div class="detail-item">
        <span>Приоритет (rank)</span>
        <strong class="mono">${m.rank !== null ? '#' + m.rank : '—'}</strong>
      </div>
      <div class="detail-item">
        <span>Прогноз скорости (p10–p90)</span>
        <strong class="mono">${predRateBlock}</strong>
      </div>
      <div class="detail-item">
        <span>Глубина скважины</span>
        <strong class="mono">${row.depth !== null ? row.depth.toLocaleString('ru-RU') + ' м' : '—'}</strong>
      </div>
    </div>
    <div class="detail-explanation">
      <span>Ключевые факторы риска (SHAP)</span>
      ${renderFactorChipsHtml(m.topFactors, m.explanation)}
    </div>
    ${rateExplHtml}
    <div class="rec-box">
      <span>Рекомендация по зоне</span>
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
    const srv = await checkServerHealth();
    if (!srv.online) {
      throw new Error('Нет связи с локальным сервером FastAPI. Запустите start_demo.bat и повторите загрузку.');
    }
    if (!srv.modelLoaded) {
      throw new Error(srv.error || 'Модель классификации не загружена. Поместите model.joblib в artifacts/model.joblib и нажмите «Перезагрузить».');
    }
    await uploadFileToServer(file);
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
    'Приоритет', 'Скважина', 'Риск, %', 'Зона / Статус',
    'Прогноз скорости, мм/год', 'p10, мм/год', 'p90, мм/год',
    'Месторождение', 'Глубина, м', 'Факторы', 'Рекомендация'
  ];
  const body = rows.map(row => {
    const m = getRowMetrics(row);
    return [
      m.rank ?? '',
      row.well,
      m.riskPct ?? '',
      m.statusLabel,
      m.isRatePredicted ? m.displayRate.toFixed(2) : '',
      m.predP10 !== null ? m.predP10.toFixed(2) : '',
      m.predP90 !== null ? m.predP90.toFixed(2) : '',
      row.field,
      row.depth ?? '',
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
