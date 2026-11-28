/** Pure, testable selection and display calculations. Yields are in percentage points. */
export function modelLabel(id) {
  return id === 'RW' ? 'Random walk' : `${id.replace(/[0-9]/g, '')}(${id.slice(-1)})`;
}

export function resolveModel(snapshot, maturity, horizon, family, lag) {
  const evaluation = snapshot.evaluation[String(horizon)];
  if (!evaluation || !snapshot.config.maturities.includes(maturity)) throw new Error('Unsupported forecast selection');
  if (family === 'RW') return 'RW';
  if (family === 'BEST') return evaluation.selected[maturity].all;
  if (!['AR', 'VAR'].includes(family)) throw new Error('Unsupported model family');
  if (lag === 'BEST') return evaluation.selected[maturity][family];
  if (!snapshot.config.lags.includes(Number(lag))) throw new Error('Unsupported lag order');
  return `${family}${lag}`;
}

export function selectedResult(snapshot, maturity, horizon, family, lag) {
  const id = resolveModel(snapshot, maturity, horizon, family, lag);
  const m = snapshot.config.maturities.indexOf(maturity);
  const h = Number(horizon);
  const model = snapshot.models[id];
  const observed = snapshot.observations.yields.at(-1)[m];
  const predicted = model.yield_path[h - 1][m];
  const ranking = snapshot.evaluation[String(h)].rankings[maturity];
  const evaluation = snapshot.evaluation[String(h)];
  const selectionScope = family === 'BEST' ? 'all' : ['AR', 'VAR'].includes(family) && lag === 'BEST' ? family : null;
  const testRanking = evaluation.test.rankings[maturity];
  const benchmark = testRanking.find(row => row.model === 'RW');
  const accuracy = selectionScope ? selectionAccuracy(evaluation.test, selectionScope, m) : testRanking.find(row => row.model === id);
  const factors = model.factor_path?.[h - 1] ?? null;
  const loadings = snapshot.config.loadings[m];
  const contributions = factors?.map((factor, i) => factor * loadings[i]) ?? null;
  return { id, maturity, horizon: h, maturityIndex: m, predicted, observed,
    changeBp: (predicted - observed) * 100, rw: observed, factors, loadings,
    contributions, accuracy, benchmark, ranking, selectionScope,
    validationAccuracy: ranking.find(row => row.model === id), target: snapshot.target_dates[h - 1] };
}

export function selectionAccuracy(test, scope, maturityIndex) {
  const error = test.strategies[scope].rmse_pp[maturityIndex];
  const benchmark = test.rw_rmse_pp[maturityIndex];
  return { model: `SELECT_${scope}`, family: scope, label: scope === 'all' ? 'Choose AR or VAR' : `Choose ${scope} lag`,
    rmse_pp: error, rmse_bp: 100 * error,
    improvement_vs_rw_pct: benchmark ? 100 * (1 - error / benchmark) : null };
}

export function freshness(meta, now = new Date()) {
  const startOfMonth = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), 1));
  const expectedOrigin = new Date(startOfMonth.getTime() - 86400000).toISOString().slice(0, 10);
  const retrievalAgeHours = (now.getTime() - new Date(meta.retrieved_at).getTime()) / 3600000;
  const dailyAgeDays = (now.getTime() - new Date(`${meta.latest_daily_date}T00:00:00Z`).getTime()) / 86400000;
  const reasons = [];
  if (!Number.isFinite(retrievalAgeHours) || retrievalAgeHours > 48) reasons.push('No successful data retrieval in the last 48 hours');
  if (meta.origin < expectedOrigin) reasons.push(`Latest completed month ${expectedOrigin} is not yet included`);
  if (dailyAgeDays > 7) reasons.push('Latest complete daily observation is more than seven days old');
  return { stale: reasons.length > 0, reasons, expectedOrigin, retrievalAgeHours, dailyAgeDays };
}
