import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { selectedResult, resolveModel, freshness } from '../../assets/treasury-lab/logic.mjs';

const directory = new URL('../../assets/treasury-lab/data/', import.meta.url);
const manifest = JSON.parse(readFileSync(new URL('manifest.json', directory)));
const data = JSON.parse(readFileSync(new URL(manifest.snapshot, directory)));

test('all maturities, horizons, families and lags resolve to the exported engine values', () => {
  let count = 0;
  for (const maturity of data.config.maturities) for (const horizon of data.config.horizons) {
    const ranking = data.evaluation[String(horizon)].rankings[maturity];
    for (const family of ['BEST', 'AR', 'VAR', 'RW']) for (const lag of ['BEST', '1', '2', '3', '4', '5']) {
      const result = selectedResult(data, maturity, horizon, family, lag);
      assert.equal(result.predicted, data.models[result.id].yield_path[horizon - 1][result.maturityIndex]);
      assert.equal(result.target, data.target_dates[horizon - 1]);
      assert.ok(Math.abs(result.changeBp - (result.predicted - result.observed) * 100) < 1e-10);
      if (family === 'BEST' || (lag === 'BEST' && family !== 'RW')) {
        const candidates = ranking.filter(row => row.model !== 'RW' && (family === 'BEST' || row.family === family));
        assert.equal(result.validationAccuracy.rmse_pp, Math.min(...candidates.map(row => row.rmse_pp)));
        const strategy = data.evaluation[String(horizon)].test.strategies[result.selectionScope];
        assert.equal(result.accuracy.rmse_pp, strategy.rmse_pp[result.maturityIndex]);
      }
      if (family === 'RW') { assert.equal(result.changeBp, 0); assert.equal(result.factors, null); }
      else assert.ok(Math.abs(result.contributions.reduce((sum, value) => sum + value, 0) - result.predicted) < 1e-10);
      count++;
    }
  }
  assert.equal(count, 768);
});

test('freshness distinguishes retrieval health, eligible month and daily publication', () => {
  const meta = { retrieved_at: '2026-11-28T06:23:00Z', latest_daily_date: '2026-11-27', origin: '2026-10-31' };
  assert.equal(freshness(meta, new Date('2026-11-28T12:00:00Z')).stale, false);
  assert.equal(freshness(meta, new Date('2026-12-02T12:00:00Z')).stale, true);
  assert.equal(freshness(meta, new Date('2026-12-02T12:00:00Z')).expectedOrigin, '2026-11-30');
  const failedRetrieval = { ...meta, retrieved_at: '2026-11-20T06:23:00Z' };
  assert.ok(freshness(failedRetrieval, new Date('2026-11-28T12:00:00Z')).reasons.some(reason => reason.includes('48 hours')));
  assert.equal(freshness({ ...meta, retrieved_at: 'invalid' }, new Date('2026-11-28T12:00:00Z')).stale, true);
});

test('unsupported configurations fail explicitly', () => {
  assert.throws(() => resolveModel(data, '30Y', 1, 'AR', '1'));
  assert.throws(() => resolveModel(data, '10Y', 2, 'AR', '1'));
  assert.throws(() => resolveModel(data, '10Y', 1, 'AR', '8'));
});


test('automatic choices use rolling validation, while reported strategy errors come from later targets', () => {
  for (const horizon of data.config.horizons) {
    const evaluation = data.evaluation[String(horizon)];
    const test = evaluation.test;
    assert.equal(evaluation.validation.window_months, 72);
    assert.equal(evaluation.recent.window_months, 12);
    assert.equal(test.origins[0], '2021-12-31');
    for (const [m, maturity] of data.config.maturities.entries()) {
      for (const [family, scope] of [['BEST', 'all'], ['AR', 'AR'], ['VAR', 'VAR']]) {
        const result = selectedResult(data, maturity, horizon, family, 'BEST');
        const strategy = test.strategies[scope];
        const squaredErrors = test.actual.map((row, j) => (row[m] - strategy.predictions[j][m]) ** 2);
        assert.ok(Math.abs(result.accuracy.rmse_pp - Math.sqrt(squaredErrors.reduce((a, b) => a + b, 0) / test.n)) < 1e-12);
        assert.equal(result.id, evaluation.validation.selected[maturity][scope]);
      }
    }
  }
});
