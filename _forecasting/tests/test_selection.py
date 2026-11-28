"""Independent checks of window boundaries, information availability and held-out errors."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from selection import MODEL_IDS, analyze_forecasts


class RollingSelectionTests(unittest.TestCase):
    def setUp(self):
        self.targets = pd.date_range("2016-01-31", "2026-10-31", freq="ME")
        self.origins = self.targets - pd.offsets.MonthEnd(1)
        self.actual = np.zeros((len(self.targets), 2))
        self.forecasts = {name: np.full_like(self.actual, 3.0) for name in [*MODEL_IDS, "RW"]}
        self.forecasts["AR1"][:] = 1
        self.forecasts["VAR2"][:] = 2
        # A different maturity should select a different specification.
        self.forecasts["VAR2"][:, 1] = .5

    def analysis(self, actual=None, forecasts=None):
        return analyze_forecasts(self.targets, self.origins, self.actual if actual is None else actual,
                                 self.forecasts if forecasts is None else forecasts,
                                 self.targets[-1], ["short", "long"])

    def test_first_and_next_windows_and_test_dates(self):
        result = self.analysis()
        test = result["test"]
        self.assertEqual(test["origins"][0], "2021-12-31")
        self.assertEqual(test["dates"][0], "2022-01-31")
        self.assertEqual(test["validation_windows"][0]["start"], "2016-01-31")
        self.assertEqual(test["validation_windows"][1]["start"], "2016-02-29")
        self.assertEqual(test["validation_windows"][1]["end"], "2022-01-31")
        self.assertTrue(all(row["n"] == 72 for row in test["validation_windows"]))
        self.assertEqual(result["validation"]["start"], "2020-11-30")
        self.assertEqual(result["validation"]["end"], "2026-10-31")
        self.assertEqual(result["recent"]["start"], "2025-11-30")
        self.assertEqual(result["recent"]["n"], 12)

    def test_future_actuals_and_future_candidate_predictions_cannot_change_first_choice(self):
        result = self.analysis()["test"]["strategies"]["all"]
        actual = self.actual.copy()
        future = self.targets > pd.Timestamp("2021-12-31")
        actual[future] = 1000
        forecasts = {k: v.copy() for k, v in self.forecasts.items()}
        # Even candidate errors at the first test target must not enter its selection.
        forecasts["VAR5"][future] = 1000
        changed = self.analysis(actual, forecasts)["test"]["strategies"]["all"]
        self.assertEqual(result["selected_models"][0], ["AR1", "VAR2"])
        self.assertEqual(changed["selected_models"][0], result["selected_models"][0])
        self.assertEqual(changed["predictions"][0], result["predictions"][0])

    def test_expired_errors_do_not_influence_current_selection(self):
        result = self.analysis()
        actual = self.actual.copy()
        actual[self.targets < pd.Timestamp(result["validation"]["start"])] = 1000
        changed = self.analysis(actual)
        self.assertEqual(result["selected"], changed["selected"])
        self.assertEqual(result["rankings"], changed["rankings"])

    def test_recent_winner_is_diagnostic_and_does_not_replace_six_year_winner(self):
        forecasts = {k: v.copy() for k, v in self.forecasts.items()}
        forecasts["VAR5"][-12:] = 0
        result = self.analysis(forecasts=forecasts)
        self.assertEqual(result["selected"]["short"]["all"], "AR1")
        self.assertEqual(result["recent"]["selected"]["short"]["all"], "VAR5")

    def test_family_restrictions_and_deterministic_ties(self):
        forecasts = {name: np.ones_like(self.actual) for name in [*MODEL_IDS, "RW"]}
        result = self.analysis(forecasts=forecasts)
        for selected in result["selected"].values():
            self.assertEqual(selected, {"all": "AR1", "AR": "AR1", "VAR": "VAR1"})

    def test_zero_benchmark_and_invalid_candidates(self):
        forecasts = {k: v.copy() for k, v in self.forecasts.items()}
        forecasts["RW"][:] = 0
        result = self.analysis(forecasts=forecasts)
        self.assertTrue(all(row["improvement_vs_rw_pct"] is None for row in result["rankings"]["short"]))
        forecasts.pop("AR5")
        with self.assertRaisesRegex(ValueError, "Missing common-sample"):
            self.analysis(forecasts=forecasts)

    def test_contemporaneous_targets_and_incomplete_calendars_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'targets must follow'):
            analyze_forecasts(self.targets, self.targets, self.actual, self.forecasts,
                              self.targets[-1], ['short', 'long'])
        rows = np.arange(len(self.targets)) != 15
        with self.assertRaisesRegex(ValueError, 'consecutive month-ends'):
            analyze_forecasts(self.targets[rows], self.origins[rows], self.actual[rows],
                              {k: v[rows] for k, v in self.forecasts.items()}, self.targets[-1], ['short', 'long'])


if __name__ == "__main__":
    unittest.main()
