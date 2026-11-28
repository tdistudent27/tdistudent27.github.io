import { selectedResult, selectionAccuracy, modelLabel, freshness } from './logic.mjs';

const root = document.getElementById('treasury-lab');
const $ = id => document.getElementById(id);
const number = (value, digits = 3) => Number(value).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits });
const signed = (value, digits = 1) => `${value > 0 ? '+' : value < 0 ? '−' : ''}${number(Math.abs(value), digits)}`;
const date = value => new Date(`${value.slice(0, 10)}T00:00:00Z`).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
const timestamp = value => `${new Date(value).toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short', timeZone: 'UTC' })} UTC`;
const put = (id, value) => { $(id).textContent = value; };
const charts = new Map();
let snapshot;
let current;
let range = '5';
let highPrecision = false;
let appliedFamily = 'BEST';
const driverNames = ['Level', 'Slope', 'Curvature'];
const driverSymbols = ['β₁', 'β₂', 'β₃'];

function palette() {
  const css = getComputedStyle(root);
  return { ink: css.getPropertyValue('--lab-ink').trim(), muted: css.getPropertyValue('--lab-muted').trim(),
    line: css.getPropertyValue('--lab-line').trim(), bg: css.getPropertyValue('--lab-bg').trim(),
    blue: css.getPropertyValue('--lab-blue').trim(), teal: css.getPropertyValue('--lab-teal').trim(),
    amber: css.getPropertyValue('--lab-amber').trim(), violet: css.getPropertyValue('--lab-violet').trim() };
}

function baseOption() {
  const p = palette();
  return { animation: !matchMedia('(prefers-reduced-motion: reduce)').matches,
    animationDuration: 350, color: [p.ink, p.muted, p.teal, p.amber],
    textStyle: { fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif', color: p.ink },
    aria: { enabled: true }, grid: { left: 58, right: 20, top: innerWidth < 700 ? 78 : 50, bottom: 45, containLabel: false },
    legend: { top: 0, left: 0, textStyle: { color: p.muted, fontSize: 12 }, itemWidth: 20, itemHeight: 8 },
    tooltip: { trigger: 'axis', confine: true, backgroundColor: p.bg, borderColor: p.line,
      textStyle: { color: p.ink, fontSize: 13 }, axisPointer: { type: 'line', lineStyle: { color: p.muted, type: 'dashed' } } },
    xAxis: { axisLine: { lineStyle: { color: p.line } }, axisTick: { show: false }, axisLabel: { color: p.muted, fontSize: 12 } },
    yAxis: { type: 'value', scale: true, name: 'Yield (%)', nameTextStyle: { color: p.muted, align: 'left' },
      splitLine: { lineStyle: { color: p.line, type: 'dashed', opacity: .65 } },
      axisLabel: { color: p.muted, fontSize: 12, formatter: value => number(value, 1) } } };
}

function draw(id, option) {
  if (!window.echarts) throw new Error('The local chart library could not be loaded. Reload the page.');
  if (!charts.has(id)) charts.set(id, echarts.init($(id), null, { renderer: 'svg' }));
  const chart = charts.get(id);
  chart.setOption(option, true);
  return chart;
}

function line(name, data, color, dashed = false, extra = {}) {
  return { name, type: 'line', data, symbol: 'circle', symbolSize: 5, showSymbol: false,
    lineStyle: { width: 2, color, type: dashed ? 'dashed' : 'solid' }, itemStyle: { color }, ...extra };
}

function drawCurve() {
  const p = palette();
  const { maturityIndex: m, horizon: h, id } = current;
  const predicted = snapshot.models[id].yield_path[h - 1];
  const benchmark = snapshot.models.RW.yield_path[h - 1];
  const labels = snapshot.config.maturities;
  const option = baseOption();
  option.xAxis = { ...option.xAxis, type: 'category', data: labels, boundaryGap: false, name: 'Treasury maturity', nameLocation: 'middle', nameGap: 30, nameTextStyle: { color: p.muted } };
  option.series = [
    line(`${id === 'RW' ? 'Random Walk' : modelLabel(id)} forecast`, predicted, p.teal, false, { showSymbol: true, lineStyle: { width: 3, color: p.teal },
      markPoint: { symbol: 'circle', symbolSize: 13, label: { show: false }, data: [{ coord: [m, predicted[m]] }] },
      markLine: { symbol: 'none', label: { show: false }, lineStyle: { color: p.teal, opacity: .3 }, data: [{ xAxis: m }] } }),
    ...(id === 'RW' ? [] : [line('Random Walk forecast', benchmark, p.amber, true, { symbol: 'diamond', showSymbol: true, lineStyle: { width: 2, color: p.amber, type: [8, 4, 2, 4] } })]),
  ];
  option.tooltip.formatter = items => `<strong>${items[0].axisValue} Treasury · ${date(current.target)}</strong><br>` + items.map(item => `${item.marker}${item.seriesName}: <strong>${number(item.value)}%</strong>`).join('<br>');
  const chart = draw('curve-chart', option);
  chart.off('click');
  chart.on('click', params => {
    if (!Number.isInteger(params.dataIndex)) return;
    $('maturity').value = labels[params.dataIndex];
    render();
  });
  put('curve-subtitle', `Forecast date: ${date(current.target)}`);
  put('curve-explanation', `Each point is a different Treasury maturity, from 3 months to 10 years. ${id === 'RW' ? 'Every point is a Random Walk forecast' : 'Both curves are forecasts'} for the same date: ${date(current.target)}.`);
  put('curve-note', id === 'RW' ? 'Random Walk predicts that each yield stays at its last observed monthly value. Hover for values; click a maturity to select it.' : `Solid teal: ${modelLabel(id)} forecast. Dashed orange: Random Walk, which forecasts unchanged yields. Hover for values; click a maturity to select it.`);
}

function drawCurveFit() {
  $('fit-details').hidden = current.id === 'RW';
  if (current.id === 'RW' || !$('fit-details').open) return;
  const p = palette();
  const option = baseOption();
  option.xAxis = { ...option.xAxis, type: 'category', data: snapshot.config.maturities,
    name: 'Treasury maturity', nameLocation: 'middle', nameGap: 25, nameTextStyle: { color: p.muted } };
  option.series = [line('Observed', snapshot.observations.yields.at(-1), p.blue, false, { showSymbol: true }),
    line('Fitted Diebold–Li', snapshot.observations.fitted_yields.at(-1), p.violet, true,
      { symbol: 'rect', showSymbol: true, lineStyle: { color: p.violet, width: 2, type: 'dotted' } })];
  option.tooltip.valueFormatter = value => `${number(value)}%`;
  put('fit-caption', `Both curves describe ${date(snapshot.meta.origin)}, before the forecast begins. Observed is the actual monthly data; fitted is the curve reconstructed from that same month’s estimated level, slope and curvature. It uses estimated factors, whereas the forecast uses projected future factors.`);
  draw('fit-chart', option);
}

function historyStart() {
  if (range === 'all') return 0;
  return Math.max(0, snapshot.observations.dates.length - Number(range) * 12);
}

function drawHistory() {
  const p = palette();
  const obs = snapshot.observations;
  const start = historyStart();
  const m = current.maturityIndex;
  const model = snapshot.models[current.id];
  const observed = obs.dates.slice(start).map((d, i) => [d, obs.yields[start + i][m]]);
  const future = [[snapshot.meta.origin, current.observed], ...snapshot.target_dates.slice(0, current.horizon).map((d, i) => [d, model.yield_path[i][m]])];
  const rw = [[snapshot.meta.origin, current.observed], ...snapshot.target_dates.slice(0, current.horizon).map(d => [d, current.observed])];
  const option = baseOption();
  option.grid.bottom = 65;
  option.xAxis = { ...option.xAxis, type: 'time', name: 'Calendar date', nameLocation: 'middle', nameGap: 27, nameTextStyle: { color: p.muted }, axisLabel: { color: p.muted, hideOverlap: true, formatter: '{MMM} {yyyy}' } };
  option.dataZoom = [{ type: 'inside', filterMode: 'none' }, { type: 'slider', bottom: 0, height: 20, borderColor: p.line, textStyle: { color: p.muted }, brushSelect: false }];
  option.series = [line('Observed', observed, p.blue),
    line(`${modelLabel(current.id)} forecast`, future, p.teal, true, { showSymbol: true,
      markLine: { symbol: 'none', label: { show: false }, lineStyle: { color: p.muted, type: 'dotted' }, data: [{ xAxis: snapshot.meta.origin }] } }),
    line('No change (random walk)', rw, p.amber, true, { symbol: 'diamond', lineStyle: { width: 2, color: p.amber, type: [8, 4, 2, 4] } })];
  option.tooltip.valueFormatter = value => `${number(value)}%`;
  draw('history-chart', option);
  const treasury = $('maturity').querySelector(`option[value="${current.maturity}"]`).textContent;
  put('history-title', `The ${treasury} yield over time`);
  put('history-explanation', `This chart follows only the ${treasury.toLowerCase()}. It shows how its yield changed in the past, then the model’s monthly predictions through ${date(current.target)}. The horizontal axis now shows calendar dates.`);
}

function drawFactors() {
  $('rw-factor-note').hidden = current.id !== 'RW';
  if (!$('factor-details').open) return;
  const p = palette();
  const obs = snapshot.observations;
  const start = historyStart();
  const model = snapshot.models[current.id];
  $('rw-factor-note').hidden = current.id !== 'RW';
  for (let factor = 0; factor < 3; factor++) {
    const option = baseOption();
    option.grid = { left: 45, right: 12, top: 35, bottom: 30 };
    option.legend = { show: false };
    option.xAxis = { ...option.xAxis, type: 'time', axisLabel: { color: p.muted, hideOverlap: true, formatter: '{yyyy}', fontSize: 11 } };
    option.yAxis.name = 'Factor (pp)';
    option.tooltip.valueFormatter = value => `${number(value)} pp`;
    const observed = obs.dates.slice(start).map((d, i) => [d, obs.factors[start + i][factor]]);
    option.series = [line('Estimated factor', observed, [p.blue, p.violet, p.amber][factor])];
    if (model.factor_path) {
      const projected = [[snapshot.meta.origin, obs.factors.at(-1)[factor]], ...snapshot.target_dates.slice(0, current.horizon).map((d, i) => [d, model.factor_path[i][factor]])];
      option.series.push(line('Forecast factor', projected, [p.blue, p.violet, p.amber][factor], true, { showSymbol: true, symbol: 'diamond', lineStyle: { color: [p.blue, p.violet, p.amber][factor], width: 3, type: 'dashed' }, markLine: { symbol: 'none', label: { show: false }, lineStyle: { color: p.muted, type: 'dotted' }, data: [{ xAxis: snapshot.meta.origin }] } }));
    }
    draw(`factor-${factor}`, option);
  }
}


function drawErrorComparison(id, rows, detailed = false) {
  const p = palette();
  const option = baseOption();
  const activeModel = detailed ? snapshot.evaluation[String(current.horizon)].validation.selected[current.maturity][selectionScope()] : current.accuracy.model;
  option.legend = { show: false };
  option.grid = { left: detailed ? 85 : (innerWidth < 700 ? 130 : 175), right: 60, top: 16, bottom: 40 };
  option.xAxis = { type: 'value', name: 'Forecast error (RMSE, bp)', nameLocation: 'middle', nameGap: 26,
    nameTextStyle: { color: p.muted }, axisLabel: { color: p.muted, fontSize: 12 },
    splitLine: { lineStyle: { color: p.line, type: 'dashed' } } };
  option.yAxis = { type: 'category', inverse: true,
    data: rows.map(row => row.label || (row.model === 'RW' ? 'No change' : modelLabel(row.model))),
    axisLabel: { color: p.ink, fontSize: innerWidth < 700 ? 12 : 14, formatter: value => value === 'Historically Best Model' ? 'Historically Best\nModel' : value }, axisTick: { show: false }, axisLine: { show: false } };
  option.series = [{ type: 'bar', name: 'Historical forecast error', barMaxWidth: detailed ? 28 : 40,
    data: rows.map(row => ({ value: row.rmse_bp, itemStyle: {
      color: row.model === activeModel ? p.teal : row.model === 'RW' ? p.amber : row.family === 'VAR' ? p.violet : row.family === 'all' ? p.ink : p.blue,
      opacity: row.model === activeModel || row.model === 'RW' ? 1 : .75,
      borderWidth: row.model === activeModel ? 2 : 0, borderColor: p.ink,
    } })), label: { show: true, position: 'right', color: p.ink, fontSize: 12,
      formatter: item => number(item.value, 2) } }];
  option.tooltip.formatter = items => {
    const row = rows[items[0].dataIndex];
    return `${row.label || modelLabel(row.model)}<br><strong>${number(row.rmse_bp, 2)} bp RMSE</strong><br>Lower means less historical error.`;
  };
  draw(id, option);
}

function comparisonPhrase(improvement) {
  return improvement === null ? 'a relative comparison is unavailable because benchmark error is zero'
    : improvement === 0 ? 'the same error as no change'
    : `${number(Math.abs(improvement), 1)}% ${improvement > 0 ? 'less' : 'more'} error than no change`;
}

function rankingRows(rows, chosen) {
  return rows.map((row, index) => `<tr class="${row.model === chosen ? 'is-selected' : ''} ${index === 0 ? 'is-best' : ''}"><td>${index + 1}</td><td>${modelLabel(row.model)}${row.model === chosen ? ' · chosen' : ''}</td><td>${number(row.rmse_bp, 2)}</td><td>${row.improvement_vs_rw_pct === null ? 'Not defined' : `${signed(row.improvement_vs_rw_pct, 1)}%`}</td></tr>`).join('');
}

function selectionScope() {
  return current.selectionScope || (['AR', 'VAR'].includes(appliedFamily) ? appliedFamily : 'all');
}

function drawSelectionExplanation(evaluation) {
  const { maturity, horizon, id, ranking } = current;
  const scope = selectionScope();
  const validation = evaluation.validation;
  const recent = evaluation.recent;
  const winner = validation.selected[maturity][scope];
  const row = ranking.find(row => row.model === winner);
  const recentId = recent.selected[maturity][scope];
  const recentRow = recent.rankings[maturity].find(row => row.model === recentId);
  put('selection-title', current.selectionScope ? 'Why this model?' : 'Your choice and the historical alternatives');
  put('selection-verdict', current.selectionScope ? `${modelLabel(id)} had the lowest six-year validation error${scope === 'all' ? ' among AR and VAR' : ` within ${scope}`}.` : `You selected ${modelLabel(id)} directly.`);
  put('selection-reason', `For the ${maturity} Treasury at ${horizon} month${horizon === 1 ? '' : 's'} ahead, the automatic rule compares completed predictions over the same six-year window. Its winner can change each month.`);
  put('validation-window-label', current.selectionScope ? 'Used to choose · six years' : 'Automatic alternative · six years');
  put('validation-choice', `${modelLabel(winner)} · ${number(row.rmse_bp, 1)} bp RMSE`);
  put('validation-period', `${date(validation.start)} – ${date(validation.end)} · ${validation.n} scored forecasts per model.`);
  put('recent-choice', `${modelLabel(recentId)} · ${number(recentRow.rmse_bp, 1)} bp RMSE`);
  put('recent-comparison', `${date(recent.scored_start)} – ${date(recent.scored_end)}. ${comparisonPhrase(recentRow.improvement_vs_rw_pct)}. ${recentId === winner ? 'The same AR/VAR specification leads in both windows.' : 'A different AR/VAR specification leads over the recent year.'}`);
  put('selection-window-note', `Current validation: ${date(validation.start)} to ${date(validation.end)}. We score only forecasts whose targets have been observed by ${date(snapshot.meta.origin)}. A ${horizon}-month prediction waits ${horizon} month${horizon === 1 ? '' : 's'} before its error becomes available. The coefficients are re-estimated on all available history before forecasting ahead.`);
  put('evaluation-label', `${date(validation.scored_start)} to ${date(validation.scored_end)} · ${validation.n} forecasts for every specification. This window chooses the model; it does not independently test that choice.`);
  $('ranking-body').innerHTML = rankingRows(ranking, winner);
  put('validation-benchmark-note', `The selected AR/VAR winner had ${comparisonPhrase(row.improvement_vs_rw_pct)} in validation. Random Walk is a comparison, not a candidate in the automatic selector.`);
  put('recent-period', `${recent.n} completed predictions per model, ${date(recent.scored_start)} to ${date(recent.scored_end)}. The best ${scope === 'all' ? 'AR or VAR' : scope} specification had ${comparisonPhrase(recentRow.improvement_vs_rw_pct)}.`);
  $('recent-ranking-body').innerHTML = rankingRows(recent.rankings[maturity], recentId);
  if ($('ranking-details').open) drawErrorComparison('all-performance-chart', ranking, true);
}

function drawAccuracyDetails(evaluation, methodName) {
  const { accuracy, benchmark, maturityIndex: m, maturity, horizon, id, selectionScope: scope } = current;
  const test = evaluation.test;
  const improvement = accuracy.improvement_vs_rw_pct;
  put('relative-rmse', improvement === null ? 'A relative comparison is undefined because Random Walk has zero error.'
    : improvement === 0 ? `${methodName} matched Random Walk’s error score.`
    : `${methodName} had ${number(Math.abs(improvement), 2)}% ${improvement > 0 ? 'less' : 'more'} error than Random Walk.`);
  $('relative-rmse-calculation').innerHTML = improvement === null ? '' : `<math display="block" xmlns="http://www.w3.org/1998/Math/MathML" aria-label="Percentage difference in error equals the score difference divided by Random Walk error, times one hundred"><mrow><mfrac><mrow>${mathNumber(accuracy.rmse_bp, 4)}<mo>−</mo>${mathNumber(benchmark.rmse_bp, 4)}</mrow>${mathNumber(benchmark.rmse_bp, 4)}</mfrac><mo>×</mo><mn>100</mn><mo>≈</mo>${mathNumber(-improvement, 4)}<mo>%</mo></mrow></math>`;
  put('test-count-note', `Why ${test.n} forecasts? The first was made on ${date(test.origins[0])} for ${date(test.dates[0])}. The last scored forecast was made on ${date(test.origins.at(-1))} for ${date(test.dates.at(-1))}. More recent ${horizon}-month forecasts cannot be scored until their target yields are observed.`);
  put('test-choice-note', scope ? `This score follows the choices made at those ${test.n} past origins. Different dates could select different models. The ${modelLabel(id)} used for your new forecast is the latest choice, not a model applied retrospectively to every test date.` : `This score describes the fixed ${methodName} specification on the same target dates as the benchmark. The automatic selection rules are separate comparisons below.`);
  const familyScope = selectionScope();
  const validation = evaluation.validation;
  const recent = evaluation.recent;
  const validationId = validation.selected[maturity][familyScope];
  const recentId = recent.selected[maturity][familyScope];
  const validationRow = validation.rankings[maturity].find(row => row.model === validationId);
  const recentRow = recent.rankings[maturity].find(row => row.model === recentId);
  const context = [
    ['Six-year model selection', validation.scored_start, validation.scored_end, validation.n, modelLabel(validationId), validationRow.rmse_bp, validation.rankings[maturity].find(row => row.model === 'RW').rmse_bp],
    ['Recent-year check', recent.scored_start, recent.scored_end, recent.n, modelLabel(recentId), recentRow.rmse_bp, recent.rankings[maturity].find(row => row.model === 'RW').rmse_bp],
    [scope ? 'Test of past model choices' : 'Fixed specification test', test.dates[0], test.dates.at(-1), test.n, methodName, accuracy.rmse_bp, benchmark.rmse_bp],
  ];
  $('score-context-body').innerHTML = context.map(([purpose, from, to, n, method, error, rw]) => `<tr><th scope="row">${purpose}</th><td>${date(from)} – ${date(to)}</td><td>${n}</td><td>${method}</td><td>${number(error, 2)}</td><td>${number(rw, 2)}</td></tr>`).join('');
  const rows = ['all', 'AR', 'VAR'].map(scope => ({ ...selectionAccuracy(test, scope, m), label: scope === 'all' ? 'AR + VAR search' : `${scope}-only search` }));
  rows.push({ ...benchmark, label: 'Random Walk' });
  if (!scope && id !== 'RW') rows.push({ ...accuracy, label: `${modelLabel(id)} · fixed` });
  rows.sort((a, b) => a.rmse_pp - b.rmse_pp || a.model.localeCompare(b.model));
  if ($('performance-details').open && $('alternative-details').open) drawErrorComparison('alternative-performance-chart', rows);
  put('test-chart-note', `${date(test.dates[0])} – ${date(test.dates.at(-1))} · ${test.n} forecasts per approach. Every selector uses the preceding six years, and every bar uses the same target dates. Historical accuracy does not guarantee future results.`);
}

function drawPerformance() {
  const { id, accuracy, benchmark, maturityIndex: m, selectionScope: scope } = current;
  const evaluation = snapshot.evaluation[String(current.horizon)];
  const test = evaluation.test;
  drawSelectionExplanation(evaluation);
  const treasury = $('maturity').querySelector(`option[value="${current.maturity}"]`).textContent;
  put('evaluation-overview', `${treasury} · ${current.horizon}-month forecasts`);
  const methodName = scope === 'all' ? 'Historically Best Model' : scope ? `Best ${scope} lag` : id === 'RW' ? 'Random Walk' : modelLabel(id);
  const gap = accuracy.rmse_bp - benchmark.rmse_bp;
  put('performance-title', id === 'RW' ? 'How accurate was Random Walk?' : 'Which approach predicted yields better?');
  put('historical-winner', id === 'RW' ? 'Random Walk’s historical error score is shown below.'
    : gap > 0 ? 'Random Walk was more accurate.'
    : gap < 0 ? `${methodName} was more accurate.` : 'Both approaches had the same error score.');
  put('benchmark-message', scope
    ? `At each past date, ${methodName} chose ${scope === 'all' ? 'a model and lag' : 'a lag'} using the previous six years of completed forecasts. Random Walk simply predicted that the last observed yield would stay unchanged.`
    : id === 'RW' ? 'Random Walk predicts that a yield stays at its last observed monthly value.'
    : `We compared ${methodName} forecasts with Random Walk, which predicted no change from the last observed yield.`);
  put('test-period', `${test.n} completed forecasts · Target months: ${date(test.dates[0])} – ${date(test.dates.at(-1))}.`);
  put('accuracy-label', methodName);
  put('model-rmse', `${number(accuracy.rmse_bp, 2)} bp`);
  put('rw-rmse', `${number(benchmark.rmse_bp, 2)} bp`);
  put('error-gap', `${signed(gap, 2)} bp`);
  put('gap-meaning', gap > 0 ? 'More error than Random Walk' : gap < 0 ? 'Less error than Random Walk' : 'Same error score');
  $('benchmark-score-field').hidden = id === 'RW';
  $('gap-score-field').hidden = id === 'RW';
  const comparison = id === 'RW' ? [{ ...benchmark, label: 'Random Walk' }] : [{ ...accuracy, label: methodName }, { ...benchmark, label: 'Random Walk' }];
  comparison.sort((a, b) => a.rmse_pp - b.rmse_pp || a.model.localeCompare(b.model));
  drawErrorComparison('performance-chart', comparison);
  drawAccuracyDetails(evaluation, methodName);
  const ruleScope = selectionScope();
  put('test-method-note', `The explorer follows ${ruleScope === 'all' ? 'AR(1–5) and VAR(1–5)' : `${ruleScope}(1–5)`} for your maturity and horizon.${scope ? '' : ' It illustrates the automatic rule, rather than your fixed manual choice.'} Every comparison uses the same target dates, including the no-change benchmark.`);
  const slider = $('decision-slider');
  if (slider.dataset.horizon !== String(current.horizon)) slider.value = '0';
  slider.max = String(test.n - 1);
  slider.dataset.horizon = String(current.horizon);
  drawTestDecision();
  const strategy = test.strategies[ruleScope];
  put('test-statistics', `Test origins: ${date(test.origins[0])} to ${date(test.origins.at(-1))}. Targets: ${date(test.dates[0])} to ${date(test.dates.at(-1))}; ${test.n} scored decisions. Selection-rule RMSE: ${number(strategy.rmse_pp[m] * 100, 2)} bp; no-change RMSE: ${number(test.rw_rmse_pp[m] * 100, 2)} bp.`);
  $('test-decisions-body').innerHTML = test.dates.slice(-12).map((target, index) => {
    const j = test.n - Math.min(12, test.n) + index;
    return `<tr><td>${date(test.origins[j])}</td><td>${date(target)}</td><td>${modelLabel(strategy.selected_models[j][m])}</td><td>${number(strategy.predictions[j][m])}</td><td>${number(test.actual[j][m])}</td><td>${signed(strategy.errors_pp[j][m] * 100, 1)}</td></tr>`;
  }).join('');
}

function drawTestDecision() {
  const test = snapshot.evaluation[String(current.horizon)].test;
  const j = Math.max(0, Math.min(Number($('decision-slider').value), test.n - 1));
  const window = test.validation_windows[j];
  const scope = selectionScope();
  const strategy = test.strategies[scope];
  const m = current.maturityIndex;
  const chosen = modelLabel(strategy.selected_models[j][m]);
  const predicted = strategy.predictions[j][m];
  const actual = test.actual[j][m];
  const error = strategy.errors_pp[j][m];
  const treasury = $('maturity').querySelector(`option[value="${current.maturity}"]`).textContent.toLowerCase();
  put('decision-intro', `Go back to ${date(test.origins[j])}. The automatic rule is choosing ${scope === 'all' ? 'a model' : `the ${scope} lag`} to predict the ${treasury} yield ${current.horizon} month${current.horizon === 1 ? '' : 's'} ahead. The future yield is still unknown.`);
  put('decision-number', `Forecast ${j + 1} of ${test.n}`);
  $('decision-previous').disabled = j === 0;
  $('decision-next').disabled = j === test.n - 1;
  $('decision-example').innerHTML = `<div><span>1 · Choose the model</span><time datetime="${test.origins[j]}">${date(test.origins[j])}</time><strong class="lab-case-number">${chosen}</strong><p>It had the lowest error on earlier forecasts for this maturity and horizon.</p></div><div><span>2 · Predict the yield</span><time datetime="${test.dates[j]}">For ${date(test.dates[j])}</time><strong class="lab-case-number" id="decision-predicted">${number(predicted)}%</strong><p>The model’s prediction, made ${current.horizon} month${current.horizon === 1 ? '' : 's'} in advance.</p></div><div><span>3 · Observe the result</span><time datetime="${test.dates[j]}">On ${date(test.dates[j])}</time><strong class="lab-case-number" id="decision-actual">${number(actual)}%</strong><p>The yield actually observed when that date arrived.</p></div>`;
  put('decision-error', error === 0 ? 'The forecast matched the observed yield.'
    : Math.abs(error * 100) < .05 ? 'The forecast was within 0.1 bp of the observed yield.'
    : `The forecast was too ${error > 0 ? 'low' : 'high'} by ${number(Math.abs(error * 100), 1)} bp (${number(Math.abs(error))} percentage points).`);
  put('decision-context', `The overall error score above combines all ${test.n} forecasts using RMSE. This example shows the outcome of just one forecast.`);
  put('decision-detail-note', `For this choice, each candidate had ${window.n} completed forecasts, with observed targets from ${date(window.scored_start)} to ${date(window.scored_end)}. The six-year calendar window was ${date(window.start)} to ${date(window.end)}. The outcome shown here, on ${date(test.dates[j])}, was excluded from this choice; it could enter later choices only after being observed.`);
}

function matrix(values, digits) {
  return `<div class="lab-matrix"><table aria-label="VAR coefficient matrix, rows are output factors and columns are input factors"><thead><tr><th scope="col"></th>${driverSymbols.map(symbol => `<th scope="col">${symbol}</th>`).join('')}</tr></thead><tbody>${values.map((row, i) => `<tr><th scope="row">${driverSymbols[i]}</th>${row.map(value => `<td>${number(value, digits)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}

function mathNumber(value, digits) {
  return value < 0 ? `<mrow><mo>−</mo><mn>${number(Math.abs(value), digits)}</mn></mrow>` : `<mn>${number(value, digits)}</mn>`;
}


function driverValues(values, explain = false) {
  const descriptions = [
    'Common borrowing-rate level. A rise lifts yields at every maturity equally.',
    'Short rates relative to long rates. A rise lifts the short end more, flattening the usual long-minus-short spread.',
    'The middle of the curve. A rise adds a larger hump at intermediate maturities.',
  ];
  return `<div class="lab-driver-values">${values.map((value, i) => `<div class="lab-driver-${i}"><span>${driverNames[i]}</span>${explain ? `<p class="lab-driver-meaning">${descriptions[i]}</p>` : ''}<strong>${number(value)}</strong></div>`).join('')}</div>`;
}

function forecastRoute() {
  const h = current.horizon;
  const steps = [...new Set([1, ...(h > 1 ? [2] : []), h])];
  return `<ol class="lab-forecast-route" aria-label="Monthly forecasting steps"><li><strong>Start</strong><span>${date(snapshot.meta.origin)}</span><small>Estimated factors</small></li>${steps.map((step, i) => `${i > 0 && step > steps[i - 1] + 1 ? '<li class="lab-route-gap" aria-label="Continue through the intervening months">…</li>' : ''}<li><strong>${step === h ? 'Your target' : `Step ${step}`}</strong><span>${date(snapshot.target_dates[step - 1])}</span><small>${step === 1 ? 'Predict from recent factors' : 'Reuse earlier predictions'}</small></li>`).join('')}</ol>`;
}

function drawCalculationSteps() {
  const model = snapshot.models[current.id];
  put('contribution-title', current.id === 'RW' ? 'A simple forecast: no yield change' : 'Three drivers add up to your forecast');
  if (current.id === 'RW') {
    put('calculation-intro', 'This benchmark answers a simpler question: what if the selected Treasury yield stays where it was at the last complete month?');
    $('calculation-steps').innerHTML = `<div class="lab-rw-calculation"><div><span>Observed on ${date(snapshot.meta.origin)}</span><strong>${number(current.observed)}%</strong></div><span class="lab-equals" aria-hidden="true">=</span><div><span>Forecast for ${date(current.target)}</span><strong>${number(current.predicted)}%</strong></div></div><p class="lab-chart-note">The random walk carries this observed yield forward. It does not predict or combine Diebold–Li factors.</p>`;
    put('contribution-chart-intro', 'There are no factor contributions for the no-change forecast: the observed yield is carried forward directly.');
    put('factor-dynamics-intro', 'These lines show the three patterns fitted to past observed curves. They provide historical context; this benchmark does not use them to predict yields.');
    return;
  }
  put('calculation-intro', 'Treasury yields tend to move together. The model summarizes the whole curve with three patterns, forecasts those patterns, then uses them to rebuild the rate at your chosen maturity.');
  const slopeDirection = Math.sign(current.contributions[1]);
  const curvatureDirection = Math.sign(current.contributions[2]);
  const adjustments = slopeDirection === curvatureDirection && slopeDirection !== 0
    ? `Both slope and curvature ${slopeDirection > 0 ? 'add to' : 'reduce'} the projected level at this maturity`
    : `Slope ${slopeDirection > 0 ? 'raises' : slopeDirection < 0 ? 'lowers' : 'does not adjust'} the projected yield; curvature ${curvatureDirection > 0 ? 'raises' : curvatureDirection < 0 ? 'lowers' : 'does not adjust'} it`;
  $('calculation-steps').innerHTML = `<ol class="lab-calculation"><li><div class="lab-calculation-heading"><span>1</span><div><h3>Describe the observed curve</h3><p>Fitting all eight yields on ${date(snapshot.meta.origin)} gives the three factor estimates below. Together they describe the curve’s height, tilt and bend.</p></div></div>${driverValues(snapshot.observations.factors.at(-1), true)}</li><li><div class="lab-calculation-heading"><span>2</span><div><h3>Predict how those patterns evolve</h3><p>${modelLabel(current.id)} learns from ${model.family === 'AR' ? 'each factor’s own recent values' : 'the recent values of all three factors together'}. It uses ${model.lag} recent monthly value${model.lag === 1 ? '' : 's'} per factor as inputs, with relationships estimated from the full history.</p></div></div>${forecastRoute()}<p class="lab-step-connection">After the first month, predicted factors join the recent history used for the next step. Repeating the same fitted rule reaches ${date(current.target)}, with these projected factors:</p>${driverValues(current.factors)}</li><li><div class="lab-calculation-heading"><span>3</span><div><h3>Turn the projected curve into your Treasury yield</h3><p>Maturity determines the weights: level enters fully, slope matters more at the short end, and curvature matters most in the middle. Applying your ${current.maturity} weights converts the three projections into yield contributions.</p></div></div><div class="lab-contribution-sum">${current.contributions.map((value, i) => `<div class="lab-driver-${i}"><span>${driverNames[i]}</span><strong>${signed(value, 3)} <small>pp</small></strong><small>Projected factor × maturity weight<br>${number(current.factors[i])} × ${number(current.loadings[i])}</small></div>${i < 2 ? '<span class="lab-add" aria-hidden="true">+</span>' : ''}`).join('')}<span class="lab-equals" aria-hidden="true">=</span><div class="lab-sum-total"><span>Your ${current.maturity} forecast</span><strong>${number(current.predicted)}%</strong></div></div><p class="lab-step-connection">${adjustments}. Their sum is the rate forecast for ${date(current.target)}.</p><p class="lab-chart-note">pp = percentage points. These terms explain the forecasted yield level; the change from the observed yield is reported above. Displayed terms are rounded.</p></li></ol>`;
  put('contribution-chart-intro', `This chart breaks the ${number(current.predicted)}% forecast into the three terms from step 3. Bars above zero add to the yield; bars below zero subtract. Their size depends on both the projected factor and your ${current.maturity} maturity weight.`);
  put('factor-dynamics-intro', `Follow the inputs to step 2: solid lines are factors estimated from past yield curves; dashed extensions are ${modelLabel(current.id)} predictions after ${date(snapshot.meta.origin)}. Their values at ${date(current.target)} are the projected factors used in your forecast.`);
}

function drawContributions() {
  drawCalculationSteps();
  drawMath();
  drawCurveFit();
  if (!$('contribution-details').open) return;
  const p = palette();
  const option = baseOption();
  option.legend = { show: false };
  option.grid.top = 35;
  option.yAxis.name = 'Yield contribution (pp)';
  option.tooltip.valueFormatter = value => `${signed(value, 3)} percentage points`;
  option.yAxis.scale = false;
  option.xAxis = { ...option.xAxis, type: 'category', data: driverNames,
    axisLabel: { color: p.muted, interval: 0, fontSize: 12 } };
  if (current.contributions) {
    option.series = [{ type: 'bar', barMaxWidth: 100,
      data: current.contributions.map((value, i) => ({ value, itemStyle: { color: [p.blue, p.violet, p.amber][i] } })),
      label: { show: true, position: 'top', color: p.ink, formatter: item => signed(item.value, 3) } }];
    put('contribution-note', 'Compare bar sizes to see which driver contributes most at this maturity; the weights change when you choose a different Treasury.');
  } else {
    option.xAxis.show = false; option.yAxis.show = false; option.series = [];
    option.graphic = [{ type: 'text', left: 'center', top: '40%', style: {
      text: `${number(current.observed)}% observed = ${number(current.predicted)}% forecast`, fill: p.ink, fontSize: innerWidth < 500 ? 14 : 18 } }];
    put('contribution-note', 'The no-change model has no factor contributions.');
  }
  draw('contribution-chart', option);
}


function iterationTable(model, digits) {
  const steps = [...new Set([1, ...(current.horizon > 1 ? [2] : []), current.horizon])];
  const row = (label, when, values) => `<tr><th scope="row">${label}</th><td>${date(when)}</td>${values.map(value => `<td>${number(value, digits)}</td>`).join('')}</tr>`;
  return `<div class="lab-table-wrap"><table class="lab-table lab-iteration-table"><caption>Actual ${modelLabel(current.id)} factor path: first steps and the chosen target</caption><thead><tr><th scope="col">Step</th><th scope="col">Month</th>${driverNames.map(name => `<th scope="col">${name}</th>`).join('')}</tr></thead><tbody>${row('Start · estimated', snapshot.meta.origin, snapshot.observations.factors.at(-1))}${steps.map(step => row(`${step}${step === current.horizon ? ' · target' : ' · predicted'}`, snapshot.target_dates[step - 1], model.factor_path[step - 1])).join('')}</tbody></table></div>`;
}

function drawMath() {
  const openSections = new Set([...$('math-content').querySelectorAll('details[open]')].map(section => section.id));
  const { id, maturityIndex: m, predicted, factors, loadings, contributions } = current;
  const model = snapshot.models[id];
  const digits = highPrecision ? 6 : 4;
  const f = value => number(value, digits);
  const latest = snapshot.observations.factors.at(-1);
  if (id === 'RW') {
    $('math-content').innerHTML = `<h3>Carry the last observed rate to the target date</h3><p>Here y is the observed ${current.maturity} yield, t is ${date(snapshot.meta.origin)}, h is ${current.horizon} month${current.horizon === 1 ? '' : 's'}, and τ is the Treasury maturity (${snapshot.config.tau_months[m]} months). The hat marks a forecast.</p><div class="lab-equation"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML" aria-label="Future yield forecast equals the observed yield"><mrow><msub><mover><mi>y</mi><mo>^</mo></mover><mrow><mi>t</mi><mo>+</mo><mi>h</mi></mrow></msub><mo>(</mo><mi>τ</mi><mo>)</mo><mo>=</mo><msub><mi>y</mi><mi>t</mi></msub><mo>(</mo><mi>τ</mi><mo>)</mo><mo>=</mo>${mathNumber(predicted, digits)}<mo>%</mo></mrow></math></div><p>The equation holds this rate fixed until ${date(current.target)}. Expected change: 0 bp. No factor projection, AR equation or VAR matrix applies.</p>`;
    return;
  }
  const numericTerms = factors.map((beta, i) => `<mtr><mtd columnalign="right"><mtext>${driverNames[i]}</mtext></mtd><mtd><mo>=</mo></mtd><mtd columnalign="left"><mrow><mo>(</mo>${mathNumber(beta, digits)}<mo>×</mo>${mathNumber(loadings[i], digits)}<mo>)</mo></mrow></mtd></mtr>`).join('');
  let html = `<h3>Audit the last step for your ${current.maturity} Treasury</h3><p>The equation converts the factors projected by ${modelLabel(id)} for ${date(current.target)} into one yield. Each factor is scaled by this maturity’s sensitivity, called its loading or weight.</p><dl class="lab-math-key"><div><dt>β̂₁, β̂₂, β̂₃</dt><dd>The projected level, slope and curvature from step 2, in percentage points. A hat means “predicted”.</dd></div><div><dt>L₁, L₂, L₃</dt><dd>Fixed, unitless maturity weights. They turn a factor into its contribution to the selected yield.</dd></div><div><dt>ŷ</dt><dd>The combined yield forecast, expressed in percent.</dd></div></dl><div class="lab-equation"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML" aria-label="Yield forecast equals each projected factor multiplied by its weight, summed across the three drivers"><mrow><mover><mi>y</mi><mo>^</mo></mover><mo>=</mo><msub><mover><mi>β</mi><mo>^</mo></mover><mn>1</mn></msub><msub><mi>L</mi><mn>1</mn></msub><mo>+</mo><msub><mover><mi>β</mi><mo>^</mo></mover><mn>2</mn></msub><msub><mi>L</mi><mn>2</mn></msub><mo>+</mo><msub><mover><mi>β</mi><mo>^</mo></mover><mn>3</mn></msub><msub><mi>L</mi><mn>3</mn></msub></mrow></math></div><p>Substitute the engine’s projected factors and your maturity weights:</p><div class="lab-equation"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mtable rowspacing="0.4em">${numericTerms}</mtable></math><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mover><mi>y</mi><mo>^</mo></mover><mo>=</mo>${mathNumber(contributions[0], digits)}<mo>+</mo><mo>(</mo>${mathNumber(contributions[1], digits)}<mo>)</mo><mo>+</mo><mo>(</mo>${mathNumber(contributions[2], digits)}<mo>)</mo><mo>=</mo>${mathNumber(predicted, digits)}<mo>%</mo></mrow></math></div>
  <details class="lab-detail" id="factor-weights"><summary>Why this Treasury has these weights</summary><p>The same projected factors imply different yields at different maturities. These fixed functions determine how strongly each maturity responds; they are not re-estimated when you change a control.</p><p>τ is maturity in months: ${snapshot.config.tau_months[m]} for your Treasury. λ = ${snapshot.config.lambda} is the fixed decay parameter governing how the sensitivities change with maturity.</p><div class="lab-equation"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mtable columnalign="right center left" rowspacing="0.6em"><mtr><mtd><msub><mi>L</mi><mn>1</mn></msub><mo>(</mo><mi>τ</mi><mo>)</mo></mtd><mtd><mo>=</mo></mtd><mtd><mn>1</mn></mtd></mtr><mtr><mtd><msub><mi>L</mi><mn>2</mn></msub><mo>(</mo><mi>τ</mi><mo>)</mo></mtd><mtd><mo>=</mo></mtd><mtd><mfrac><mrow><mn>1</mn><mo>−</mo><msup><mi>e</mi><mrow><mo>−</mo><mi>λ</mi><mi>τ</mi></mrow></msup></mrow><mrow><mi>λ</mi><mi>τ</mi></mrow></mfrac></mtd></mtr><mtr><mtd><msub><mi>L</mi><mn>3</mn></msub><mo>(</mo><mi>τ</mi><mo>)</mo></mtd><mtd><mo>=</mo></mtd><mtd><msub><mi>L</mi><mn>2</mn></msub><mo>(</mo><mi>τ</mi><mo>)</mo><mo>−</mo><msup><mi>e</mi><mrow><mo>−</mo><mi>λ</mi><mi>τ</mi></mrow></msup></mtd></mtr></mtable></math></div><p>The table lets you check the inputs separately: how each estimated factor changes, which weight applies, and the resulting projected contribution.</p><div class="lab-table-wrap"><table class="lab-table"><caption>${current.maturity}: factor estimates at ${date(snapshot.meta.origin)} and projections for ${date(current.target)}</caption><thead><tr><th scope="col">Driver</th><th scope="col">Estimated</th><th scope="col">Projected</th><th scope="col">Weight</th><th scope="col">Contribution (pp)</th></tr></thead><tbody>${factors.map((beta, i) => `<tr><th scope="row">${driverNames[i]} ${driverSymbols[i]}</th><td>${f(latest[i])}</td><td>${f(beta)}</td><td>${f(loadings[i])}</td><td>${f(contributions[i])}</td></tr>`).join('')}</tbody></table></div></details>`;
  const coefficients = model.coefficients;
  html += `<details class="lab-detail" id="model-coefficients"><summary>${model.family === 'AR' ? 'Estimated AR equations: how a factor’s past predicts its future' : 'Estimated VAR equations: how the factors predict one another'}</summary><p>This is the fitted rule used in step 2. ${model.family === 'AR' ? 'Each factor has its own equation, using only that factor’s recent observations.' : 'Each next factor can use recent observations of all three, allowing their histories to interact.'} The rule predicts one month, then repeats until your ${current.horizon}-month target.</p><dl class="lab-math-key"><div><dt>s and p</dt><dd>s is the month reached at a given step. p = ${model.lag} is the number of recent monthly values per factor used as inputs. The sum sign ∑ means add those p lagged terms.</dd></div><div><dt>${model.family === 'AR' ? 'i, cᵢ and φᵢⱼ' : 'β, c and Aⱼ'}</dt><dd>${model.family === 'AR' ? 'i identifies level, slope or curvature. cᵢ is a fitted constant added to each prediction; φᵢⱼ is the fitted multiplier on that factor’s value j months back.' : 'β groups [level, slope, curvature]ᵀ. c contains three fitted constants; Aⱼ contains multipliers linking values j months back to the next three predictions.'}</dd></div></dl>`;
  if (model.family === 'AR') {
    html += `<div class="lab-equation"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML" aria-label="Next factor prediction equals its intercept plus the weighted recent values of that factor"><mrow><msub><mover><mi>β</mi><mo>^</mo></mover><mrow><mi>i</mi><mo>,</mo><mi>s</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><msub><mi>c</mi><mi>i</mi></msub><mo>+</mo><munderover><mo>∑</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mi>p</mi></munderover><msub><mi>φ</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub><msub><mi>β</mi><mrow><mi>i</mi><mo>,</mo><mi>s</mi><mo>−</mo><mi>j</mi><mo>+</mo><mn>1</mn></mrow></msub></mrow></math></div>`;
  } else {
    html += `<div class="lab-equation"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML" aria-label="Next factor vector prediction equals intercepts plus coefficient matrices times the recent factor vectors"><mrow><msub><mover><mi mathvariant="bold">β</mi><mo>^</mo></mover><mrow><mi>s</mi><mo>+</mo><mn>1</mn></mrow></msub><mo>=</mo><mi mathvariant="bold">c</mi><mo>+</mo><munderover><mo>∑</mo><mrow><mi>j</mi><mo>=</mo><mn>1</mn></mrow><mi>p</mi></munderover><msub><mi>A</mi><mi>j</mi></msub><msub><mi mathvariant="bold">β</mi><mrow><mi>s</mi><mo>−</mo><mi>j</mi><mo>+</mo><mn>1</mn></mrow></msub></mrow></math></div>`;
  }
  html += `<p>Start with the latest estimated factors. Once a future month is reached, its predicted values replace unavailable observations in the next step’s inputs. The coefficients stay fixed throughout these ${current.horizon} month${current.horizon === 1 ? '' : 's'}.</p>${iterationTable(model, digits)}<h4>Read the fitted parameters</h4><p>The maturity weights L describe where a factor affects the curve. These time-series coefficients describe how factors evolve from one month to the next. Least squares fits the constants and multipliers to minimize squared one-month prediction errors over the estimation history.</p><p>${model.family === 'AR' ? 'Each column below belongs to one factor. The first-step calculation uses its actual recent observations and these fitted coefficients.' : 'In each matrix, a row predicts one output factor; columns contain the effects of level, slope and curvature, in that order. Entries off the diagonal allow one factor’s past to help predict another.'}</p>`;
  if (model.family === 'AR') {
    html += `<div class="lab-coefficients">${coefficients.ar.map((row, factor) => `<div><h4>${driverNames[factor]} ${driverSymbols[factor]}</h4><p>Intercept c: ${f(coefficients.intercepts[factor])}</p><table class="lab-table"><thead><tr><th>Lag j</th><th>Coefficient φ</th></tr></thead><tbody>${row.map((value, i) => `<tr><td>${i + 1}</td><td>${f(value)}</td></tr>`).join('')}</tbody></table><p class="lab-first-step">First prediction: ${f(coefficients.intercepts[factor])} + ${row.map((value, i) => `(${f(value)} × ${f(snapshot.observations.factors.at(-i - 1)[factor])})`).join(' + ')} = ${f(model.factor_path[0][factor])}.</p></div>`).join('')}</div>`;
  } else {
    html += `<p>Intercepts c, in level/slope/curvature order: [${coefficients.intercepts.map(f).join(', ')}]ᵀ.</p><div class="lab-coefficients">${coefficients.var.map((values, lag) => `<div><h4>A<sub>${lag + 1}</sub> · ${lag + 1} month${lag === 0 ? '' : 's'} back</h4>${matrix(values, digits)}</div>`).join('')}</div>`;
  }
  html += `</details><details class="lab-detail" id="estimation-details"><summary>Connect the model forecast to the observed yield change</summary><p>The model fits a smooth curve, so its fitted starting yield can differ from the actual observed yield. The headline change compares your projected yield directly with the observed ${current.maturity} yield, rather than with its fitted approximation.</p><dl class="lab-math-key"><div><dt>Observed at origin</dt><dd>${f(current.observed)}%</dd></div><div><dt>Fitted at origin</dt><dd>${f(snapshot.observations.fitted_yields.at(-1)[m])}%</dd></div><div><dt>Forecast at target</dt><dd>${f(predicted)}%</dd></div></dl><p>To express the difference in basis points, multiply the percentage-point change by 100:</p><div class="lab-equation"><math display="block" xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mo>(</mo>${mathNumber(predicted, digits)}<mo>−</mo>${mathNumber(current.observed, digits)}<mo>)</mo><mo>×</mo><mn>100</mn><mo>=</mo>${mathNumber(current.changeBp, highPrecision ? 6 : 2)}<mtext> bp</mtext></mrow></math></div><p>Fitted using ${snapshot.meta.estimation_n} completed monthly factor observations, ${date(snapshot.meta.estimation_start)} to ${date(snapshot.meta.origin)}; the first ${model.lag} supply the initial lags. The latest monthly curve uses the daily observation of ${date(snapshot.meta.origin_source_date)}. <a href="https://github.com/${snapshot.meta.research_repository}/tree/${snapshot.meta.research_commit}" target="_blank" rel="noopener">Research implementation</a>.</p></details>`;
  $('math-content').innerHTML = html;
  $('math-content').querySelectorAll('details').forEach(section => { section.open = openSections.has(section.id); });
}

function drawEducation() {
  if ($('how-panel').hidden || !snapshot) return;
  const p = palette();
  const betas = ['level', 'slope', 'curvature'].map(name => Number($(`${name}-slider`).value));
  ['level', 'slope', 'curvature'].forEach((name, i) => put(`${name}-slider-value`, number(betas[i], 2)));
  const tau = Array.from({ length: 120 }, (_, i) => i + 1);
  const lambda = snapshot.config.lambda;
  const slope = tau.map(t => (1 - Math.exp(-lambda * t)) / (lambda * t));
  const curvature = tau.map((t, i) => slope[i] - Math.exp(-lambda * t));
  const values = tau.map((t, i) => [t, betas[0] + betas[1] * slope[i] + betas[2] * curvature[i]]);
  const option = baseOption();
  option.legend = { show: false };
  option.grid.top = 30;
  option.xAxis = { ...option.xAxis, type: 'value', name: 'Maturity (months)', nameLocation: 'middle', nameGap: 25, nameTextStyle: { color: p.muted } };
  option.series = [line('Illustrative curve', values, p.teal)];
  draw('education-chart', option);
  if (!$('loadings-chart').closest('details').open) return;
  const load = baseOption();
  load.xAxis = { ...option.xAxis };
  load.yAxis.name = 'Factor loading';
  load.yAxis.scale = false;
  load.series = [line('Level', tau.map(t => [t, 1]), p.blue), line('Slope', tau.map((t, i) => [t, slope[i]]), p.violet, true), line('Curvature', tau.map((t, i) => [t, curvature[i]]), p.amber, true, { lineStyle: { color: p.amber, width: 2, type: 'dotted' } })];
  draw('loadings-chart', load);
}


function updateFreshness() {
  if (!snapshot) return;
  const state = freshness(snapshot.meta);
  const status = $('data-status');
  status.classList.toggle('is-stale', state.stale);
  const warnings = [];
  if (!Number.isFinite(state.retrievalAgeHours) || state.retrievalAgeHours > 48) warnings.push('The last successful data check was over two days ago.');
  if (snapshot.meta.origin < state.expectedOrigin) warnings.push(`Forecasts are still waiting for the month ending ${date(state.expectedOrigin)}.`);
  if (state.dailyAgeDays > 7) warnings.push('The latest complete daily curve from FRED is over a week old.');
  const wasOpen = status.querySelector('details')?.open;
  status.innerHTML = `<div class="lab-status-heading"><span class="lab-status-label">${state.stale ? 'Update delayed' : 'Data up to date'}</span><span>Forecasts use completed months only.</span></div><dl class="lab-date-grid"><div><dt>Latest daily data</dt><dd>${date(snapshot.meta.latest_daily_date)}</dd></div><div><dt>Month used for forecasts</dt><dd>${date(snapshot.meta.origin)}</dd></div><div><dt>Last successful update</dt><dd>${timestamp(snapshot.meta.retrieved_at)}</dd></div></dl>${warnings.length ? `<p class="lab-freshness-warning">${warnings.join(' ')} The last valid forecasts are still shown.</p>` : ''}<details class="lab-date-explanation"${wasOpen ? ' open' : ''}><summary>Why are these dates different?</summary><p><strong>Daily data</strong> is the latest date with all eight Treasury yields available on FRED. It can be newer than the data used by the model.</p><p><strong>Forecast data</strong> ends with the latest completed month. Each month uses its last available complete daily curve, labelled at calendar month-end. The current month is excluded.</p><p><strong>Last successful update</strong> is when FRED was last checked successfully. The saved forecasts were generated at ${timestamp(snapshot.meta.generated_at)}. Clicking Generate Forecast displays a saved result rather than recalculating a model.</p></details>`;
}

function updateControls() {
  const family = $('model').value;
  $('lag-field').hidden = !['AR', 'VAR'].includes(family);
  $('lag').disabled = $('lag-field').hidden;
  put('model-help', family === 'BEST' ? 'Lowest validation error over the previous six years.'
    : family === 'RW' ? 'Assume the observed monthly yield stays unchanged.'
    : family === 'AR' ? 'Predicts each of the three drivers separately.' : 'Predicts the drivers together, using their interactions.');
  if (snapshot) {
    const target = snapshot.target_dates[Number($('horizon').value) - 1];
    put('selection-preview', `${$('maturity').selectedOptions[0].textContent} yield on ${date(target)}, using monthly data through ${date(snapshot.meta.origin)}.`);
  }
}

function render(reuseSelection = false) {
  if (!reuseSelection) {
    current = selectedResult(snapshot, $('maturity').value, $('horizon').value, $('model').value, $('lag').value);
    appliedFamily = $('model').value;
  }
  const model = snapshot.models[current.id];
  $('results').hidden = false;
  put('result-title', `${$('maturity').querySelector(`option[value="${current.maturity}"]`).textContent} · ${current.horizon} months ahead`);
  put('forecast-yield', number(current.predicted));
  put('forecast-change', `${signed(current.changeBp, 1)} bp`);
  $('forecast-change').classList.toggle('is-lower', current.changeBp < 0);
  put('direction-caption', current.changeBp > 0 ? 'A higher yield than the observed monthly rate' : current.changeBp < 0 ? 'A lower yield than the observed monthly rate' : 'The observed monthly yield, unchanged');
  put('latest-yield', `${number(current.observed)}%`);
  put('rw-yield', `${number(current.rw)}%`);
  put('selected-model', modelLabel(current.id));
  put('forecast-origin', date(snapshot.meta.origin));
  put('target-label', `· ${date(current.target)}`);
  put('estimation-sample', `Estimation sample: ${date(snapshot.meta.estimation_start)} – ${date(snapshot.meta.origin)}`);
  put('update-date', `Forecast generated: ${timestamp(snapshot.meta.generated_at)}`);
  put('result-date-summary', `Forecast for ${date(current.target)} · based on ${date(snapshot.meta.origin)} data`);
  updateControls();
  if (!reuseSelection) put('selection-state', '');
  drawCurve(); drawHistory(); drawFactors(); drawPerformance(); drawContributions();
  root.dataset.ready = 'true';
  root.dataset.selectedModel = current.id;
  root.dataset.selectedMaturity = current.maturity;
  root.dataset.selectedHorizon = String(current.horizon);
}

async function fetchBytes(url, noCache = false) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 20000);
  try {
    const response = await fetch(url, { cache: noCache ? 'no-store' : 'default', signal: controller.signal });
    if (!response.ok) throw new Error(`Data request failed (${response.status})`);
    return new Uint8Array(await response.arrayBuffer());
  } finally { clearTimeout(timer); }
}

async function boot() {
  updateControls();
  const state = document.createElement('p');
  state.id = 'selection-state'; state.className = 'lab-control-note'; state.setAttribute('aria-live', 'polite');
  $('forecast-form').append(state);
  try {
    const manifestUrl = new URL(root.dataset.manifest, location.href);
    const manifest = JSON.parse(new TextDecoder().decode(await fetchBytes(manifestUrl, true)));
    if (manifest.schema_version !== 2 || !/^snapshot-[a-f0-9]{20}\.json$/.test(manifest.snapshot)) throw new Error('Unsupported or invalid data manifest');
    const bytes = await fetchBytes(new URL(manifest.snapshot, manifestUrl));
    const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), b => b.toString(16).padStart(2, '0')).join('');
    if (digest !== manifest.sha256) throw new Error('Forecast data integrity check failed');
    snapshot = JSON.parse(new TextDecoder().decode(bytes));
    if (snapshot.schema_version !== 2 || ['origin', 'generated_at', 'retrieved_at', 'latest_daily_date'].some(key => snapshot.meta[key] !== manifest[key])) throw new Error('Inconsistent forecast metadata');
    for (const [i, name] of ['level', 'slope', 'curvature'].entries()) $(`${name}-slider`).value = snapshot.observations.factors.at(-1)[i];
    // Defer guarantees dependency order for classic scripts; wait if the module arrives first.
    if (!window.echarts) await new Promise((resolve, reject) => {
      let attempts = 0;
      const timer = setInterval(() => {
        if (window.echarts) { clearInterval(timer); resolve(); }
        else if (++attempts > 100) { clearInterval(timer); reject(new Error('Chart library did not load')); }
      }, 50);
    });
    updateFreshness();
    updateControls();
    $('generate-button').disabled = false;
    render();
    drawEducation();
  } catch (error) {
    $('results').hidden = true;
    $('generate-button').disabled = true;
    $('lab-error').hidden = false;
    put('lab-error', `The validated forecast snapshot could not be loaded. No substitute values are shown. Please try again later. ${error.message}`);
    put('data-status', 'Forecast data unavailable');
  }
}

$('forecast-form').addEventListener('submit', event => { event.preventDefault(); if (snapshot) render(); });
$('forecast-form').addEventListener('change', () => { updateControls(); put('selection-state', 'Ready to update. Click Generate Forecast to show this selection.'); });
$('how-button').addEventListener('click', () => {
  const opening = $('how-panel').hidden;
  $('how-panel').hidden = !opening;
  $('how-button').setAttribute('aria-expanded', String(opening));
  if (opening) { drawEducation(); charts.forEach(chart => chart.resize()); }
});
$('close-how').addEventListener('click', () => { $('how-panel').hidden = true; $('how-button').setAttribute('aria-expanded', 'false'); $('how-button').focus(); });
document.querySelectorAll('.lab-sliders input').forEach(input => input.addEventListener('input', drawEducation));
document.querySelectorAll('.lab-range button').forEach(button => button.addEventListener('click', () => {
  range = button.dataset.range;
  document.querySelectorAll('.lab-range button').forEach(other => other.setAttribute('aria-pressed', String(other === button)));
  if (snapshot) { drawHistory(); drawFactors(); }
}));

root.addEventListener('toggle', event => {
  const detail = event.target;
  if (!(detail instanceof HTMLDetailsElement) || !detail.open || !current) return;
  if (detail.id === 'factor-details') drawFactors();
  if (detail.id === 'fit-details') drawCurveFit();
  if (detail.id === 'contribution-details') drawContributions();
  if (['ranking-details', 'performance-details', 'alternative-details'].includes(detail.id)) drawPerformance();
  if ($('how-panel').contains(detail)) drawEducation();
  charts.forEach(chart => chart.resize());
}, true);
$('decision-slider').addEventListener('input', () => { if (current) drawTestDecision(); });
for (const [id, step] of [['decision-previous', -1], ['decision-next', 1]]) {
  $(id).addEventListener('click', () => {
    if (!current) return;
    const slider = $('decision-slider');
    slider.value = String(Math.max(0, Math.min(Number(slider.value) + step, Number(slider.max))));
    drawTestDecision();
  });
}
$('precision-toggle').addEventListener('click', () => {
  highPrecision = !highPrecision;
  $('precision-toggle').setAttribute('aria-pressed', String(highPrecision));
  put('precision-toggle', highPrecision ? 'Show fewer decimals' : 'Show six decimals');
  drawMath();
});
$('download-result').addEventListener('click', () => {
  if (!current) return;
  const evaluation = snapshot.evaluation[String(current.horizon)];
  const blob = new Blob([JSON.stringify({ ...current, meta: snapshot.meta, selection_policy: snapshot.config.selection, validation: evaluation.validation, recent: evaluation.recent, test: evaluation.test, coefficients: snapshot.models[current.id].coefficients }, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a'); link.href = url; link.download = `treasury-${current.maturity}-${current.horizon}m-${current.id}.json`; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
let mobileCharts = innerWidth < 700;
new ResizeObserver(() => {
  const mobile = innerWidth < 700;
  if (snapshot && mobile !== mobileCharts) {
    mobileCharts = mobile;
    render(true); drawEducation();
  }
  charts.forEach(chart => chart.resize());
}).observe(root);
new MutationObserver(() => { if (snapshot) { render(true); drawEducation(); } }).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
setInterval(updateFreshness, 60000);
boot();
