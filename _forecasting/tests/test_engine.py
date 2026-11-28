"""Numerical parity, selection chronology and failure-preservation tests."""

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine
from src.data_loader import to_monthly_end
from src.forecasting import fit_ar_and_forecast_horizon, fit_var_and_forecast_horizon


def fixture_daily():
    """Synthetic test-only curves; never published as production results."""
    rng = np.random.default_rng(2026)
    index = pd.date_range("1990-01-31", "2024-03-31", freq="ME")
    factors = np.zeros((len(index), 3))
    factors[0] = [5, -1, 1]
    for i in range(1, len(index)):
        factors[i] = [0.12, -0.02, 0.01] + factors[i - 1] * [.975, .9, .8] + rng.normal(0, .08, 3)
    loadings = engine.diebold_li_loadings(engine.TAU, engine.LAMBDA_NS)
    values = factors @ loadings.T + rng.normal(0, .015, (len(index), 8))
    daily_dates = pd.DatetimeIndex([pd.offsets.BDay().rollback(d) for d in index])
    return pd.DataFrame(values, index=daily_dates, columns=engine.MATURITIES)


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.daily = fixture_daily()
        cls.snapshot = engine.build_snapshot(cls.daily, "2024-04-01", "2024-04-01T06:23:00Z")

    def test_all_configs_match_original_research_forecasts(self):
        monthly = to_monthly_end(self.daily, as_of="2024-04-01")
        betas = engine.fit_diebold_li_betas_over_time(monthly, engine.TAU, engine.LAMBDA_NS).asfreq("ME")
        loadings = engine.diebold_li_loadings(engine.TAU, engine.LAMBDA_NS)
        for h in engine.FORECAST_HORIZONS:
            ev = self.snapshot["evaluation"][str(h)]
            self.assertEqual(len(ev["dates"]), ev["n"])
            for family, function in (("AR", fit_ar_and_forecast_horizon), ("VAR", fit_var_and_forecast_horizon)):
                for p in range(1, 6):
                    with self.subTest(family=family, lag=p, horizon=h):
                        expected = (np.array([function(betas[c], h, p) for c in betas])
                                    if family == "AR" else function(betas, h, p).to_numpy())
                        model = self.snapshot["models"][f"{family}{p}"]
                        np.testing.assert_allclose(model["factor_path"][h - 1], expected)
                        np.testing.assert_allclose(model["yield_path"][h - 1], expected @ loadings.T)
                        # Independently verify an expanding-window origin in the historical output.
                        train = betas.loc[:ev["origins"][0]]
                        past = (np.array([function(train[c], h, p) for c in train])
                                if family == "AR" else function(train, h, p).to_numpy())
                        np.testing.assert_allclose(ev["forecasts"][f"{family}{p}"][0], past @ loadings.T)
            np.testing.assert_allclose(self.snapshot["models"]["RW"]["yield_path"][h - 1], monthly.iloc[-1])

    def test_rankings_and_family_selection_are_maturity_specific(self):
        for h in engine.FORECAST_HORIZONS:
            ev = self.snapshot["evaluation"][str(h)]
            targets = pd.DatetimeIndex(ev["dates"])
            for window in (ev["validation"], ev["recent"]):
                mask = (targets >= window["start"]) & (targets <= window["end"])
                self.assertEqual(int(mask.sum()), window["n"])
                for m, maturity in enumerate(engine.MATURITIES):
                    ranking = window["rankings"][maturity]
                    rmse = {name: np.sqrt(np.mean((np.array(ev["actual"])[mask, m] - np.array(values)[mask, m]) ** 2))
                            for name, values in ev["forecasts"].items()}
                    for row in ranking:
                        self.assertAlmostEqual(row["rmse_pp"], rmse[row["model"]])
                        self.assertAlmostEqual(row["rmse_bp"], 100 * rmse[row["model"]])
                    for scope, family in (("all", None), ("AR", "AR"), ("VAR", "VAR")):
                        eligible = [name for name in engine.MODEL_IDS if family is None or name.startswith(family)]
                        expected = min(eligible, key=lambda name: (rmse[name], name))
                        self.assertEqual(window["selected"][maturity][scope], expected)

    def test_rolling_selection_never_uses_unobserved_targets(self):
        from selection import analyze_forecasts
        for h in engine.FORECAST_HORIZONS:
            ev = self.snapshot["evaluation"][str(h)]
            test = ev["test"]
            targets = pd.DatetimeIndex(ev["dates"])
            first_origin = pd.Timestamp(test["origins"][0])
            self.assertEqual(first_origin, pd.Timestamp("2021-12-31"))
            self.assertEqual(test["dates"][0], str((first_origin + pd.offsets.MonthEnd(h)).date()))
            modified = np.array(ev["actual"])
            modified[targets > first_origin] += 100
            changed = analyze_forecasts(targets, ev["origins"], modified, ev["forecasts"],
                                        self.snapshot["meta"]["origin"], engine.MATURITIES)["test"]
            for scope in ("all", "AR", "VAR"):
                self.assertEqual(changed["strategies"][scope]["selected_models"][0], test["strategies"][scope]["selected_models"][0])
                self.assertEqual(changed["strategies"][scope]["predictions"][0], test["strategies"][scope]["predictions"][0])
            self.assertEqual(test["validation_windows"][0]["start"], "2016-01-31")
            self.assertEqual(test["validation_windows"][0]["n"], 73 - h)
            for j, window in enumerate(test["validation_windows"]):
                origin = pd.Timestamp(test["origins"][j])
                self.assertEqual(window["end"], str(origin.date()))
                self.assertEqual(window["start"], str((origin - pd.offsets.MonthEnd(71)).date()))
                self.assertEqual(window["n"], int(((targets >= window["start"]) & (targets <= origin)).sum()))
                for scope, family in (("all", None), ("AR", "AR"), ("VAR", "VAR")):
                    candidates = [name for name in engine.MODEL_IDS if family is None or name.startswith(family)]
                    mask = (targets >= window["start"]) & (targets <= origin)
                    for m in range(8):
                        chosen = min(candidates, key=lambda name: (np.mean((np.array(ev["actual"])[mask, m] - np.array(ev["forecasts"][name])[mask, m]) ** 2), name))
                        self.assertEqual(test["strategies"][scope]["selected_models"][j][m], chosen)
            for scope in ("all", "AR", "VAR"):
                strategy = test["strategies"][scope]
                errors = np.array(test["actual"]) - np.array(strategy["predictions"])
                np.testing.assert_allclose(errors, strategy["errors_pp"])
                np.testing.assert_allclose(np.sqrt(np.mean(errors ** 2, axis=0)), strategy["rmse_pp"])

    def test_factor_reconstruction_and_basis_points(self):
        loadings = np.array(self.snapshot["config"]["loadings"])
        observed = np.array(self.snapshot["observations"]["yields"][-1])
        for model in self.snapshot["models"].values():
            if model["factor_path"] is not None:
                contributions = np.array(model["factor_path"])[:, None, :] * loadings[None, :, :]
                np.testing.assert_allclose(contributions.sum(axis=2), model["yield_path"], atol=1e-12)
            change = (np.array(model["yield_path"]) - observed) * 100
            np.testing.assert_allclose(change / 100 + observed, model["yield_path"])

    def test_missing_daily_values_follow_original_filtering(self):
        daily = self.daily.copy()
        extra_date = daily.index[100] - pd.Timedelta(days=1)
        daily.loc[extra_date] = daily.iloc[99]
        daily.loc[extra_date, "10Y"] = np.nan
        daily = daily.sort_index()
        _, monthly, _ = engine.prepare_daily(daily, "2024-04-01")
        pd.testing.assert_frame_equal(monthly, to_monthly_end(daily.dropna(), as_of="2024-04-01"))

    def test_missing_month_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing monthly"):
            engine.prepare_daily(self.daily.drop(self.daily.index[50]), "2024-04-01")

    def test_stale_fred_month_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Latest completed month"):
            engine.prepare_daily(self.daily.iloc[:-1], "2024-04-01")

    def test_current_month_is_excluded(self):
        daily = self.daily.copy()
        daily.loc[pd.Timestamp("2024-04-15")] = daily.iloc[-1]
        _, monthly, _ = engine.prepare_daily(daily, "2024-04-20")
        self.assertEqual(monthly.index[-1], pd.Timestamp("2024-03-31"))

    def test_outage_cannot_replace_a_valid_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            engine.publish_bundle(self.snapshot, output)
            before = (output / "manifest.json").read_bytes()
            with patch.object(engine.FredReader, "read", side_effect=requests.ConnectionError("Simulated FRED outage")):
                with self.assertRaises(requests.ConnectionError):
                    engine.retrieve_daily("2024-04-01")
            invalid = copy.deepcopy(self.snapshot)
            invalid["models"]["AR1"]["yield_path"] = []
            with self.assertRaises((ValueError, AssertionError)):
                engine.publish_bundle(invalid, output)
            self.assertEqual(before, (output / "manifest.json").read_bytes())
            engine.validate_bundle(output)

    def test_corrupted_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = engine.publish_bundle(self.snapshot, folder)
            (Path(folder) / manifest["snapshot"]).write_text('{}')
            with self.assertRaisesRegex(ValueError, "checksum"):
                engine.validate_bundle(folder)

    def test_export_rejects_nan(self):
        bad = copy.deepcopy(self.snapshot)
        bad["models"]["AR1"]["yield_path"][0][0] = float('nan')
        with self.assertRaises(ValueError):
            engine.validate_snapshot(bad)

    def test_export_rejects_changed_selection_or_test_errors(self):
        for field in ('selection', 'test_error', 'recent'):
            bad = copy.deepcopy(self.snapshot)
            if field == 'selection':
                bad['evaluation']['1']['selected']['10Y']['all'] = 'RW'
            elif field == 'test_error':
                bad['evaluation']['1']['test']['strategies']['all']['errors_pp'][0][0] += 1
            else:
                bad['evaluation']['1']['recent']['n'] = 72
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'Rolling selection or evaluation mismatch'):
                engine.validate_snapshot(bad)


if __name__ == "__main__":
    unittest.main()
