/** Zero-dependency interactive SVG charts (SAP Analytics / Fiori style + SHAP). */

const NS = 'http://www.w3.org/2000/svg';

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#039;',
  }[ch]));
}

function getTooltip() {
  let el = document.getElementById('chartTooltip');
  if (!el) {
    el = document.createElement('div');
    el.id = 'chartTooltip';
    el.className = 'chart-tooltip';
    el.hidden = true;
    document.body.appendChild(el);
  }
  return el;
}

function showTooltip(evt, html) {
  const tip = getTooltip();
  tip.innerHTML = html;
  tip.hidden = false;
  const pad = 14;
  const rect = tip.getBoundingClientRect();
  let x = evt.clientX + pad;
  let y = evt.clientY + pad;
  if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
  if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
  tip.style.left = `${Math.max(8, x)}px`;
  tip.style.top = `${Math.max(8, y)}px`;
}

function hideTooltip() {
  const tip = getTooltip();
  tip.hidden = true;
}

function createSvg(width, height) {
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.setAttribute('class', 'sap-chart-svg');
  return svg;
}

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    el.setAttribute(k, String(v));
  }
  if (text !== null) el.textContent = String(text);
  return el;
}

function bindTooltip(el, htmlFn) {
  el.addEventListener('mousemove', e => showTooltip(e, htmlFn()));
  el.addEventListener('mouseleave', hideTooltip);
}

function zoneColor(zone) {
  if (zone === 'critical') return 'var(--critical)';
  if (zone === 'high' || zone === 'red') return 'var(--red)';
  if (zone === 'medium' || zone === 'yellow') return 'var(--yellow)';
  return 'var(--green)';
}

/**
 * 1. Probability Histogram (0-100%) with Model Threshold Markers
 */
export function renderProbabilityHistogram(container, items, threshold = null, redThreshold = null, criticalThreshold = null) {
  if (!container) return;
  const valid = items.filter(x => x.riskPct !== null);
  if (!valid.length) {
    container.innerHTML = '<div class="empty-mini">Загрузите файл для построения распределения вероятностей</div>';
    return;
  }

  const bins = Array.from({ length: 10 }, (_, i) => ({
    from: i * 10,
    to: (i + 1) * 10,
    count: 0,
    critical: 0,
    high: 0,
    medium: 0,
    low: 0,
  }));

  valid.forEach(item => {
    const idx = Math.min(9, Math.max(0, Math.floor(item.riskPct / 10)));
    bins[idx].count += 1;
    if (item.zone === 'critical') bins[idx].critical += 1;
    else if (item.zone === 'high' || item.zone === 'red') bins[idx].high += 1;
    else if (item.zone === 'medium' || item.zone === 'yellow') bins[idx].medium += 1;
    else bins[idx].low += 1;
  });

  const W = 520;
  const H = 210;
  const pad = { top: 22, right: 16, bottom: 34, left: 38 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const maxCount = Math.max(1, ...bins.map(b => b.count));
  const yTicks = 4;

  const svg = createSvg(W, H);

  // Grid & Y labels
  for (let i = 0; i <= yTicks; i += 1) {
    const val = Math.round((maxCount / yTicks) * i);
    const y = pad.top + plotH - (plotH * i) / yTicks;
    svg.appendChild(svgEl('line', {
      x1: pad.left, y1: y, x2: W - pad.right, y2: y,
      class: 'chart-grid-line',
    }));
    svg.appendChild(svgEl('text', {
      x: pad.left - 8, y: y + 3,
      class: 'chart-axis-text', 'text-anchor': 'end',
    }, val));
  }

  const barStep = plotW / bins.length;
  const barW = Math.max(10, barStep - 8);

  bins.forEach((b, i) => {
    const x = pad.left + i * barStep + (barStep - barW) / 2;
    const h = (b.count / maxCount) * plotH;
    const y = pad.top + plotH - h;

    let color = 'var(--green)';
    if (b.critical > 0 && b.critical >= b.high) color = 'var(--critical)';
    else if (b.high > 0 && b.high >= b.medium) color = 'var(--red)';
    else if (b.medium > 0) color = 'var(--yellow)';

    const rect = svgEl('rect', {
      x, y, width: barW, height: Math.max(2, h), rx: 3,
      fill: color, class: 'chart-bar-interactive',
    });
    bindTooltip(rect, () => `
      <div class="tt-title">Вероятность коррозии ${b.from}% – ${b.to}%</div>
      <div class="tt-row"><span>Скважин:</span><strong>${b.count}</strong></div>
      <div class="tt-row"><span>Крит / Выс / Ср / Низ:</span><strong>${b.critical} / ${b.high} / ${b.medium} / ${b.low}</strong></div>
    `);
    svg.appendChild(rect);

    if (b.count > 0 && h > 16) {
      svg.appendChild(svgEl('text', {
        x: x + barW / 2, y: y - 4,
        class: 'chart-val-text', 'text-anchor': 'middle',
      }, b.count));
    }

    svg.appendChild(svgEl('text', {
      x: x + barW / 2, y: H - 12,
      class: 'chart-axis-text', 'text-anchor': 'middle',
    }, `${b.from}%`));
  });

  // Threshold vertical markers
  const drawMarker = (thr, color, label) => {
    if (thr === null || thr === undefined) return;
    const pct = thr <= 1 ? thr * 100 : thr;
    const mx = pad.left + (Math.min(100, Math.max(0, pct)) / 100) * plotW;
    svg.appendChild(svgEl('line', {
      x1: mx, y1: pad.top - 4, x2: mx, y2: pad.top + plotH,
      stroke: color, 'stroke-width': 1.5, 'stroke-dasharray': '4 3',
    }));
    svg.appendChild(svgEl('text', {
      x: mx + 4, y: pad.top + 8,
      fill: color, class: 'chart-marker-text',
    }, `${label} ${Math.round(pct)}%`));
  };

  drawMarker(threshold, 'var(--yellow)', 'Ср.');
  if (redThreshold !== null && redThreshold !== threshold) {
    drawMarker(redThreshold, 'var(--red)', 'Выс.');
  }
  if (criticalThreshold !== null && criticalThreshold !== redThreshold) {
    drawMarker(criticalThreshold, 'var(--critical)', 'Крит.');
  }

  container.innerHTML = '';
  container.appendChild(svg);
}

/**
 * 2. Risk Matrix Scatter Plot: Failure Probability (%) vs Corrosion Rate (mm/yr) or Depth (m)
 */
export function renderRiskMatrixScatter(container, items, hasRegression, onWellClick) {
  if (!container) return { rendered: false, mode: null };

  const ratePts = hasRegression ? items.filter(it => it.riskPct !== null && it.displayRate !== null) : [];
  const depthPts = items.filter(it => it.riskPct !== null && it.depth !== null);
  const cofPts = items.filter(it => it.riskPct !== null && it.cofScore !== null && it.cofScore !== undefined);

  let mode = null;
  let pts = [];
  if (ratePts.length) {
    mode = 'rate';
    pts = ratePts;
  } else if (depthPts.length) {
    mode = 'depth';
    pts = depthPts;
  } else if (cofPts.length) {
    mode = 'cof';
    pts = cofPts;
  }

  if (!pts.length) {
    container.innerHTML = '<div class="empty-mini">Недостаточно данных для построения матрицы рисков</div>';
    return { rendered: false, mode: null };
  }

  const getY = p => (mode === 'rate' ? p.displayRate : mode === 'depth' ? p.depth : p.cofScore);
  const yVals = pts.map(getY);
  const yMaxRaw = Math.max(...yVals, mode === 'rate' ? 1 : mode === 'depth' ? 500 : 10);
  const yMax = mode === 'rate'
    ? Math.ceil(yMaxRaw * 1.15 * 10) / 10
    : mode === 'depth'
      ? Math.ceil((yMaxRaw * 1.1) / 500) * 500
      : Math.max(10, Math.ceil(yMaxRaw * 1.15));
  const yLabel = mode === 'rate'
    ? 'Скорость коррозии (ML), мм/год'
    : mode === 'depth'
      ? 'Глубина скважины, м'
      : 'Индекс последствий (CoF), баллы';

  const W = 560;
  const H = 260;
  const pad = { top: 20, right: 20, bottom: 38, left: 52 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const svg = createSvg(W, H);

  // Critical upper-right quadrant highlight (SAP Risk Matrix style)
  const critX = pad.left + plotW * 0.6;
  const critH = plotH * 0.5;
  svg.appendChild(svgEl('rect', {
    x: critX, y: pad.top, width: plotW * 0.4, height: critH,
    fill: 'rgba(239, 68, 68, 0.08)', rx: 4,
  }));
  svg.appendChild(svgEl('text', {
    x: pad.left + plotW - 6, y: pad.top + 14,
    fill: 'var(--critical)', class: 'chart-marker-text', 'text-anchor': 'end',
  }, 'Приоритетная зона проверки'));

  // Grid Y
  for (let i = 0; i <= 4; i += 1) {
    const val = (yMax / 4) * i;
    const y = pad.top + plotH - (plotH * i) / 4;
    svg.appendChild(svgEl('line', {
      x1: pad.left, y1: y, x2: W - pad.right, y2: y,
      class: 'chart-grid-line',
    }));
    svg.appendChild(svgEl('text', {
      x: pad.left - 8, y: y + 3,
      class: 'chart-axis-text', 'text-anchor': 'end',
    }, mode === 'rate' ? val.toFixed(1) : Math.round(val)));
  }

  // Grid X (0..100%)
  for (let i = 0; i <= 5; i += 1) {
    const pct = i * 20;
    const x = pad.left + (plotW * i) / 5;
    svg.appendChild(svgEl('line', {
      x1: x, y1: pad.top, x2: x, y2: pad.top + plotH,
      class: 'chart-grid-line',
    }));
    svg.appendChild(svgEl('text', {
      x, y: H - 16,
      class: 'chart-axis-text', 'text-anchor': 'middle',
    }, `${pct}%`));
  }

  // Axis captions
  svg.appendChild(svgEl('text', {
    x: pad.left + plotW / 2, y: H - 2,
    class: 'chart-axis-caption', 'text-anchor': 'middle',
  }, 'Вероятность наличия коррозии (ML), %'));

  svg.appendChild(svgEl('text', {
    x: -(pad.top + plotH / 2), y: 14,
    class: 'chart-axis-caption', 'text-anchor': 'middle',
    transform: 'rotate(-90)',
  }, yLabel));

  // Points (limit to 400 highest-risk points if huge dataset to stay buttery smooth)
  const renderPts = pts.length > 400
    ? [...pts].sort((a, b) => b.riskPct - a.riskPct).slice(0, 400)
    : pts;

  renderPts.forEach(p => {
    const cx = pad.left + (Math.min(100, Math.max(0, p.riskPct)) / 100) * plotW;
    const yVal = getY(p);
    const cy = pad.top + plotH - (Math.min(yMax, Math.max(0, yVal)) / yMax) * plotH;
    const color = zoneColor(p.zone);

    const dot = svgEl('circle', {
      cx, cy, r: p.zone === 'critical' ? 5 : (p.zone === 'high' || p.zone === 'red') ? 4.2 : 3.5,
      fill: color, 'fill-opacity': 0.84, stroke: 'var(--surface)', 'stroke-width': 1,
      class: 'chart-dot-interactive',
    });

    bindTooltip(dot, () => {
      const rateLine = p.isRatePredicted
        ? `<div class="tt-row"><span>Скорость (ML):</span><strong>${p.displayRate.toFixed(2)} мм/год</strong></div>`
        : '';
      const rangeLine = (p.predP10 !== null && p.predP90 !== null)
        ? `<div class="tt-row"><span>Интервал p10–p90:</span><strong>${p.predP10.toFixed(2)} – ${p.predP90.toFixed(2)}</strong></div>`
        : '';
      return `
        <div class="tt-title">Скважина ${escapeHtml(p.well)}</div>
        <div class="tt-row"><span>Месторождение:</span><strong>${escapeHtml(p.field)}</strong></div>
        <div class="tt-row"><span>Вероятность коррозии:</span><strong>${p.riskPct}%</strong></div>
        <div class="tt-row"><span>Уровень приоритета:</span><strong>${escapeHtml(p.statusLabel || p.zone)}</strong></div>
        ${rateLine}${rangeLine}${mode === 'cof' ? `<div class="tt-row"><span>Последствия (CoF):</span><strong>${p.cofScore} балл.</strong></div>` : ''}
        <div class="tt-hint">Кликните для открытия карточки</div>
      `;
    });

    dot.addEventListener('click', () => {
      hideTooltip();
      if (onWellClick) onWellClick(p.index);
    });
    svg.appendChild(dot);
  });

  container.innerHTML = '';
  container.appendChild(svg);
  return { rendered: true, mode };
}

/**
 * 2b. Top-10 Highest-Risk Wells Horizontal Bar Chart (fallback when regression is not active)
 */
export function renderTopRiskWellsChart(container, items, onWellClick) {
  if (!container) return;
  const top = items
    .filter(x => x.riskPct !== null)
    .sort((a, b) => b.riskPct - a.riskPct)
    .slice(0, 10);

  if (!top.length) {
    container.innerHTML = '<div class="empty-mini">Нет загруженных данных</div>';
    return;
  }

  const rowH = 26;
  const W = 540;
  const pad = { top: 12, right: 56, bottom: 24, left: 96 };
  const H = pad.top + pad.bottom + top.length * rowH;
  const plotW = W - pad.left - pad.right;

  const svg = createSvg(W, H);

  for (let i = 0; i <= 4; i += 1) {
    const val = i * 25;
    const x = pad.left + (plotW * i) / 4;
    svg.appendChild(svgEl('line', {
      x1: x, y1: pad.top, x2: x, y2: H - pad.bottom,
      class: 'chart-grid-line',
    }));
    svg.appendChild(svgEl('text', {
      x, y: H - 6, class: 'chart-axis-text', 'text-anchor': 'middle',
    }, `${val}%`));
  }

  top.forEach((item, idx) => {
    const cy = pad.top + idx * rowH + rowH / 2;
    const barW = Math.max(4, (Math.min(100, item.riskPct) / 100) * plotW);
    const color = zoneColor(item.zone);

    svg.appendChild(svgEl('text', {
      x: pad.left - 8, y: cy + 4,
      class: 'chart-axis-text mono', 'text-anchor': 'end',
    }, item.well));

    const rect = svgEl('rect', {
      x: pad.left, y: cy - 6, width: barW, height: 12, rx: 3,
      fill: color, 'fill-opacity': 0.88, class: 'chart-bar-interactive',
    });
    bindTooltip(rect, () => `
      <div class="tt-title">Скважина ${escapeHtml(item.well)}${item.riskOverrideApplied ? ' [P0]' : ''}</div>
      <div class="tt-row"><span>Вероятность коррозии:</span><strong>${item.riskPct}%</strong></div>
      <div class="tt-row"><span>Уровень приоритета:</span><strong>${escapeHtml(item.statusLabel || item.zone)}</strong></div>
      ${item.field && item.field !== '—' ? `<div class="tt-row"><span>Месторождение:</span><strong>${escapeHtml(item.field)}</strong></div>` : ''}
      <div class="tt-hint">Кликните для открытия карточки</div>
    `);
    rect.addEventListener('click', () => {
      hideTooltip();
      if (onWellClick) onWellClick(item.index);
    });
    svg.appendChild(rect);

    svg.appendChild(svgEl('text', {
      x: W - 6, y: cy + 4,
      fill: color, class: 'chart-val-text mono', 'text-anchor': 'end',
    }, `${item.riskPct}%`));
  });

  container.innerHTML = '';
  container.appendChild(svg);
}

/**
 * 3. SAP Bullet / Range Interval Chart: Top-10 Corrosion Rate (p10 - pred - p90)
 */
export function renderRateIntervalChart(container, items, onWellClick) {
  if (!container) return;
  const withRate = items
    .filter(x => x.isRatePredicted && x.displayRate !== null)
    .sort((a, b) => b.displayRate - a.displayRate)
    .slice(0, 10);

  if (!withRate.length) {
    container.innerHTML = '<div class="empty-mini">Модель регрессии скорости не активна — интервалы p10–p90 появятся после подключения artifacts/regression/model.joblib</div>';
    return;
  }

  const maxX = Math.max(
    1,
    ...withRate.map(x => Math.max(x.displayRate, x.predP90 ?? x.displayRate))
  ) * 1.1;

  const rowH = 26;
  const W = 540;
  const pad = { top: 14, right: 56, bottom: 26, left: 96 };
  const H = pad.top + pad.bottom + withRate.length * rowH;
  const plotW = W - pad.left - pad.right;

  const svg = createSvg(W, H);

  for (let i = 0; i <= 4; i += 1) {
    const val = (maxX / 4) * i;
    const x = pad.left + (plotW * i) / 4;
    svg.appendChild(svgEl('line', {
      x1: x, y1: pad.top, x2: x, y2: H - pad.bottom,
      class: 'chart-grid-line',
    }));
    svg.appendChild(svgEl('text', {
      x, y: H - 8, class: 'chart-axis-text', 'text-anchor': 'middle',
    }, `${val.toFixed(1)}`));
  }

  withRate.forEach((item, idx) => {
    const cy = pad.top + idx * rowH + rowH / 2;
    const xPred = pad.left + (item.displayRate / maxX) * plotW;
    const xP10 = pad.left + ((item.predP10 ?? item.displayRate) / maxX) * plotW;
    const xP90 = pad.left + ((item.predP90 ?? item.displayRate) / maxX) * plotW;
    const color = zoneColor(item.zone);

    svg.appendChild(svgEl('text', {
      x: pad.left - 8, y: cy + 4,
      class: 'chart-axis-text mono', 'text-anchor': 'end',
    }, item.well));

    // Uncertainty range bar (p10..p90)
    const rangeBar = svgEl('rect', {
      x: Math.min(xP10, xP90),
      y: cy - 4,
      width: Math.max(3, Math.abs(xP90 - xP10)),
      height: 8,
      rx: 4,
      fill: color,
      'fill-opacity': 0.28,
      class: 'chart-bar-interactive',
    });

    // Median point
    const dot = svgEl('circle', {
      cx: xPred, cy, r: 5,
      fill: color, stroke: 'var(--surface)', 'stroke-width': 1.5,
      class: 'chart-dot-interactive',
    });

    const ttHtml = () => `
      <div class="tt-title">Скважина ${escapeHtml(item.well)}</div>
      <div class="tt-row"><span>Прогноз скорости:</span><strong>${item.displayRate.toFixed(2)} мм/год</strong></div>
      <div class="tt-row"><span>Интервал p10–p90:</span><strong>${(item.predP10 ?? 0).toFixed(2)} – ${(item.predP90 ?? 0).toFixed(2)} мм/год</strong></div>
      <div class="tt-row"><span>Вероятность коррозии:</span><strong>${item.riskPct ?? '—'}%</strong></div>
    `;
    bindTooltip(rangeBar, ttHtml);
    bindTooltip(dot, ttHtml);

    const open = () => { hideTooltip(); if (onWellClick) onWellClick(item.index); };
    rangeBar.addEventListener('click', open);
    dot.addEventListener('click', open);

    svg.appendChild(rangeBar);
    svg.appendChild(dot);

    svg.appendChild(svgEl('text', {
      x: W - 6, y: cy + 4,
      class: 'chart-val-text mono', 'text-anchor': 'end',
    }, `${item.displayRate.toFixed(2)}`));
  });

  container.innerHTML = '';
  container.appendChild(svg);
}

/**
 * 4. SHAP Diverging Impact Chart (Global or Single Well)
 */
export function renderShapChart(container, factors) {
  if (!container) return;
  const valid = (factors || []).filter(f => f.shap_value !== null && f.shap_value !== undefined);
  if (!valid.length) {
    container.innerHTML = '<div class="empty-mini">SHAP-факторы появятся после расчёта моделью</div>';
    return;
  }

  const top = [...valid].sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value)).slice(0, 8);
  const maxAbs = Math.max(0.01, ...top.map(f => Math.abs(f.shap_value)));

  const rowH = 26;
  const W = 500;
  const pad = { top: 10, right: 86, bottom: 16, left: 175 };
  const H = pad.top + pad.bottom + top.length * rowH;
  const plotW = W - pad.left - pad.right;
  const zeroX = pad.left + plotW / 2;

  const svg = createSvg(W, H);

  // Zero axis line
  svg.appendChild(svgEl('line', {
    x1: zeroX, y1: pad.top, x2: zeroX, y2: H - pad.bottom,
    stroke: 'var(--border)', 'stroke-width': 1.5,
  }));

  top.forEach((f, idx) => {
    const cy = pad.top + idx * rowH + rowH / 2;
    const val = f.shap_value;
    const barW = Math.max(3, (Math.abs(val) / maxAbs) * (plotW / 2 - 4));
    const x = val >= 0 ? zeroX : zeroX - barW;
    const color = val >= 0 ? 'var(--red)' : 'var(--green)';
    const label = f.feature.length > 26 ? `${f.feature.slice(0, 25)}…` : f.feature;

    svg.appendChild(svgEl('text', {
      x: pad.left - 8, y: cy + 4,
      class: 'chart-axis-text', 'text-anchor': 'end',
    }, label));

    const rect = svgEl('rect', {
      x, y: cy - 6, width: barW, height: 12, rx: 3,
      fill: color, 'fill-opacity': 0.85, class: 'chart-bar-interactive',
    });
    const rightLabel = f.display_value ? f.display_value : `${val >= 0 ? '+' : ''}${val.toFixed(2)}`;
    bindTooltip(rect, () => `
      <div class="tt-title">${escapeHtml(f.feature)}</div>
      ${f.display_value ? `<div class="tt-row"><span>Показатель:</span><strong>${escapeHtml(f.display_value)}</strong></div>` : ''}
      <div class="tt-row"><span>Вклад SHAP:</span><strong>${val >= 0 ? '+' : ''}${val.toFixed(3)}</strong></div>
      <div class="tt-hint">${val >= 0 ? 'Повышает вероятность наличия коррозии' : 'Снижает вероятность наличия коррозии'}</div>
    `);
    svg.appendChild(rect);

    svg.appendChild(svgEl('text', {
      x: W - 4, y: cy + 4,
      fill: color, class: 'chart-val-text mono', 'text-anchor': 'end',
    }, rightLabel));
  });

  container.innerHTML = '';
  container.appendChild(svg);
}

/**
 * 5. Runs History Trend Line Chart (from SQLite runs table)
 */
export function renderRunsTrendChart(container, runs) {
  if (!container) return;
  if (!runs || runs.length < 2) {
    container.innerHTML = '<div class="empty-mini">Загрузите минимум 2 расчёта, чтобы увидеть динамику высокого и среднего риска</div>';
    return;
  }

  const ordered = [...runs].reverse(); // oldest -> newest
  const maxVal = Math.max(1, ...ordered.map(r => Math.max(r.red_count, r.yellow_count)));

  const W = 540;
  const H = 190;
  const pad = { top: 18, right: 20, bottom: 32, left: 38 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const svg = createSvg(W, H);

  for (let i = 0; i <= 3; i += 1) {
    const val = Math.round((maxVal / 3) * i);
    const y = pad.top + plotH - (plotH * i) / 3;
    svg.appendChild(svgEl('line', {
      x1: pad.left, y1: y, x2: W - pad.right, y2: y,
      class: 'chart-grid-line',
    }));
    svg.appendChild(svgEl('text', {
      x: pad.left - 8, y: y + 3,
      class: 'chart-axis-text', 'text-anchor': 'end',
    }, val));
  }

  const xStep = plotW / Math.max(1, ordered.length - 1);
  const getCoords = key => ordered.map((r, i) => ({
    x: pad.left + i * xStep,
    y: pad.top + plotH - (r[key] / maxVal) * plotH,
    run: r,
    val: r[key],
  }));

  const drawSeries = (coords, color, name) => {
    const d = coords.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`).join(' ');
    svg.appendChild(svgEl('path', {
      d, fill: 'none', stroke: color, 'stroke-width': 2.2,
    }));
    coords.forEach(p => {
      const dot = svgEl('circle', {
        cx: p.x, cy: p.y, r: 4,
        fill: color, stroke: 'var(--surface)', 'stroke-width': 1.5,
        class: 'chart-dot-interactive',
      });
      bindTooltip(dot, () => `
        <div class="tt-title">${escapeHtml(p.run.filename)}</div>
        <div class="tt-row"><span>${name}:</span><strong>${p.val} скв.</strong></div>
        <div class="tt-row"><span>Всего в расчёте:</span><strong>${p.run.total_wells}</strong></div>
      `);
      svg.appendChild(dot);
    });
  };

  drawSeries(getCoords('yellow_count'), 'var(--yellow)', 'Средний риск');
  drawSeries(getCoords('red_count'), 'var(--red)', 'Критический + Высокий');

  ordered.forEach((r, i) => {
    if (ordered.length > 6 && i % 2 !== 0 && i !== ordered.length - 1) return;
    const x = pad.left + i * xStep;
    const dt = r.created_at
      ? new Date(r.created_at).toLocaleDateString('ru-RU', { day: '2-digit', month: '2-digit' })
      : `#${i + 1}`;
    svg.appendChild(svgEl('text', {
      x, y: H - 10, class: 'chart-axis-text', 'text-anchor': 'middle',
    }, dt));
  });

  container.innerHTML = '';
  container.appendChild(svg);
}


/**
 * 6. Temperature vs Corrosion Risk Scatter Plot (Section 7.4 & 8)
 */
export function renderTemperatureCorrosionChart(container, items, onWellClick) {
  if (!container) return;
  const pts = items.filter(it => it.tempRes !== null && it.tempRes !== undefined && it.riskPct !== null);
  if (!pts.length) {
    container.innerHTML = '<div class="empty-mini">Нет данных по температуре для построения графика</div>';
    return;
  }

  const tVals = pts.map(p => p.tempRes);
  const tMin = Math.max(0, Math.floor((Math.min(...tVals) - 5) / 10) * 10);
  const tMax = Math.max(tMin + 20, Math.ceil((Math.max(...tVals) + 5) / 10) * 10);

  const W = 560;
  const H = 260;
  const pad = { top: 20, right: 20, bottom: 38, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const svg = createSvg(W, H);

  for (let i = 0; i <= 5; i += 1) {
    const pct = i * 20;
    const y = pad.top + plotH - (plotH * i) / 5;
    svg.appendChild(svgEl('line', { x1: pad.left, y1: y, x2: W - pad.right, y2: y, class: 'chart-grid-line' }));
    svg.appendChild(svgEl('text', { x: pad.left - 8, y: y + 3, class: 'chart-axis-text', 'text-anchor': 'end' }, `${pct}%`));
  }

  for (let i = 0; i <= 5; i += 1) {
    const tv = tMin + ((tMax - tMin) * i) / 5;
    const x = pad.left + (plotW * i) / 5;
    svg.appendChild(svgEl('line', { x1: x, y1: pad.top, x2: x, y2: pad.top + plotH, class: 'chart-grid-line' }));
    svg.appendChild(svgEl('text', { x, y: H - 16, class: 'chart-axis-text', 'text-anchor': 'middle' }, `${Math.round(tv)}°C`));
  }

  svg.appendChild(svgEl('text', { x: pad.left + plotW / 2, y: H - 2, class: 'chart-axis-caption', 'text-anchor': 'middle' }, 'Пластовая температура, °C'));
  svg.appendChild(svgEl('text', {
    x: -(pad.top + plotH / 2), y: 14, class: 'chart-axis-caption', 'text-anchor': 'middle', transform: 'rotate(-90)',
  }, 'Вероятность коррозии, %'));

  const renderPts = pts.length > 400
    ? [...pts].sort((a, b) => b.riskPct - a.riskPct).slice(0, 400)
    : pts;

  renderPts.forEach(p => {
    const cx = pad.left + ((Math.min(tMax, Math.max(tMin, p.tempRes)) - tMin) / (tMax - tMin)) * plotW;
    const cy = pad.top + plotH - (Math.min(100, Math.max(0, p.riskPct)) / 100) * plotH;
    const color = zoneColor(p.zone);

    const dot = svgEl('circle', {
      cx, cy, r: p.zone === 'critical' ? 4.8 : 3.6,
      fill: color, 'fill-opacity': 0.8, stroke: 'var(--surface)', 'stroke-width': 1,
      class: 'chart-dot-interactive',
    });

    bindTooltip(dot, () => `
      <div class="tt-title">Скважина ${escapeHtml(p.well)}</div>
      <div class="tt-row"><span>Месторождение:</span><strong>${escapeHtml(p.field)}</strong></div>
      <div class="tt-row"><span>T пластовая:</span><strong>${p.tempRes.toFixed(1)} °C</strong></div>
      ${p.tempWh !== null && p.tempWh !== undefined ? `<div class="tt-row"><span>T устьевая (Рамей):</span><strong>${p.tempWh.toFixed(1)} °C</strong></div>` : ''}
      <div class="tt-row"><span>Вероятность коррозии:</span><strong>${p.riskPct}%</strong></div>
      <div class="tt-row"><span>Уровень приоритета:</span><strong>${escapeHtml(p.statusLabel || p.zone)}</strong></div>
      <div class="tt-hint">Кликните для открытия карточки</div>
    `);
    dot.addEventListener('click', () => {
      hideTooltip();
      if (onWellClick) onWellClick(p.index);
    });
    svg.appendChild(dot);
  });

  container.innerHTML = '';
  container.appendChild(svg);
}
