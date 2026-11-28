"""Rolling validation and chronological scoring, using matured forecast errors only."""

import numpy as np
import pandas as pd

VALIDATION_MONTHS = 72
RECENT_MONTHS = 12
FIRST_SELECTION_ORIGIN = "2021-12-31"
MODEL_IDS = [f"{family}{p}" for family in ("AR", "VAR") for p in range(1, 6)]
SCOPES = (("all", None), ("AR", "AR"), ("VAR", "VAR"))
POLICY = {
    "validation_months": VALIDATION_MONTHS,
    "recent_months": RECENT_MONTHS,
    "first_selection_origin": FIRST_SELECTION_ORIGIN,
    "initial_validation_start": "2016-01-31",
    "initial_validation_end": "2021-12-31",
    "window_basis": "Completed target months; only errors observed by the selection origin.",
    "estimation": "Expanding-window refits at each historical forecast origin; fixed coefficients within each forecast path.",
}


def date_list(index):
    return pd.DatetimeIndex(index).strftime("%Y-%m-%d").tolist()


def select_model(ranking, family=None):
    candidates = [row for row in ranking if row["model"] != "RW"
                  and (family is None or row["family"] == family)]
    return min(candidates, key=lambda row: (row["rmse_pp"], row["model"]))["model"]


def score_models(actual, forecasts, maturities):
    """All candidates must use exactly the same target rows for a given comparison."""
    actual = np.asarray(actual)
    if len(actual) == 0:
        raise ValueError("Cannot rank an empty evaluation sample")
    rmse = {name: np.sqrt(np.mean((actual - values) ** 2, axis=0))
            for name, values in forecasts.items()}
    rankings, selected = {}, {}
    for m, maturity in enumerate(maturities):
        rows = []
        for name in [*MODEL_IDS, "RW"]:
            error, benchmark = float(rmse[name][m]), float(rmse["RW"][m])
            rows.append({"model": name, "family": "RW" if name == "RW" else name[:-1],
                         "lag": None if name == "RW" else int(name[-1]),
                         "rmse_pp": error, "rmse_bp": error * 100,
                         "improvement_vs_rw_pct": 100 * (1 - error / benchmark) if benchmark else None})
        rankings[maturity] = sorted(rows, key=lambda row: (row["rmse_pp"], row["model"]))
        selected[maturity] = {scope: select_model(rows, family) for scope, family in SCOPES}
    return rankings, selected


def window_rows(targets, origin, months):
    origin = pd.Timestamp(origin)
    start = origin - pd.offsets.MonthEnd(months - 1)
    return start, np.flatnonzero((targets >= start) & (targets <= origin))


def validation_window(targets, actual, forecasts, origin, months, maturities):
    start, rows = window_rows(targets, origin, months)
    rankings, selected = score_models(actual[rows], {k: v[rows] for k, v in forecasts.items()}, maturities)
    return {"window_months": months, "start": str(start.date()), "end": str(pd.Timestamp(origin).date()),
            "scored_start": str(targets[rows[0]].date()), "scored_end": str(targets[rows[-1]].date()),
            "n": len(rows), "rankings": rankings, "selected": selected}


def analyze_forecasts(target_dates, origins, actual, forecasts, current_origin, maturities):
    """Choose before observing a target; move validation by one month at each origin.

    The fixed 72-month calendar window initially contains fewer completed forecasts
    at long horizons: no candidate forecast is backfilled before the 2015 training
    endpoint. Test origins begin in December 2021 for every horizon.
    """
    targets = pd.DatetimeIndex(target_dates)
    origins = pd.DatetimeIndex(origins)
    actual = np.asarray(actual, dtype=float)
    forecasts = {k: np.asarray(v, dtype=float) for k, v in forecasts.items()}
    if set(forecasts) != {*MODEL_IDS, "RW"}:
        raise ValueError("Missing common-sample candidate forecasts")
    if actual.shape != (len(targets), len(maturities)) or len(origins) != len(targets):
        raise ValueError("Invalid evaluation dimensions")
    if not targets.is_monotonic_increasing or targets.has_duplicates:
        raise ValueError("Invalid evaluation target calendar")
    if len(targets) == 0 or not targets.equals(pd.date_range(targets[0], targets[-1], freq="ME")):
        raise ValueError("Evaluation targets must be consecutive month-ends")
    if not origins.equals(pd.date_range(origins[0], origins[-1], freq="ME")):
        raise ValueError("Forecast origins must be consecutive month-ends")
    horizons = targets.to_period("M").asi8 - origins.to_period("M").asi8
    if len(set(horizons)) != 1 or horizons[0] not in (1, 3, 6, 12):
        raise ValueError("Forecast targets must follow their origins by a supported horizon")
    if pd.Timestamp(current_origin) != targets[-1]:
        raise ValueError("Current selection origin must match the latest observed target month")
    if any(v.shape != actual.shape or not np.isfinite(v).all() for v in forecasts.values()) or not np.isfinite(actual).all():
        raise ValueError("Invalid historical forecast values")
    if pd.Timestamp(current_origin) < pd.Timestamp(FIRST_SELECTION_ORIGIN):
        raise ValueError("Rolling selection requires the initial 2016–2021 validation period")

    validation = validation_window(targets, actual, forecasts, current_origin, VALIDATION_MONTHS, maturities)
    recent = validation_window(targets, actual, forecasts, current_origin, RECENT_MONTHS, maturities)
    test_rows = np.flatnonzero(origins >= pd.Timestamp(FIRST_SELECTION_ORIGIN))
    strategies = {}
    choices = {scope: [] for scope, _ in SCOPES}
    predictions = {scope: [] for scope, _ in SCOPES}
    windows = []
    for j in test_rows:
        window = validation_window(targets, actual, forecasts, origins[j], VALIDATION_MONTHS, maturities)
        windows.append({key: window[key] for key in ("start", "end", "scored_start", "scored_end", "n")})
        for scope, _ in SCOPES:
            chosen = [window["selected"][maturity][scope] for maturity in maturities]
            choices[scope].append(chosen)
            predictions[scope].append([float(forecasts[name][j, m]) for m, name in enumerate(chosen)])
    if not len(test_rows):
        raise ValueError("No completed forecasts from the December 2021 test origin onward")
    test_actual = actual[test_rows]
    test_forecasts = {name: values[test_rows] for name, values in forecasts.items()}
    rankings, _ = score_models(test_actual, test_forecasts, maturities)
    rw_rmse = np.sqrt(np.mean((test_actual - test_forecasts["RW"]) ** 2, axis=0))
    for scope, _ in SCOPES:
        predicted = np.asarray(predictions[scope])
        errors = test_actual - predicted
        strategies[scope] = {"selected_models": choices[scope], "predictions": predictions[scope],
                             "errors_pp": errors.tolist(),
                             "rmse_pp": np.sqrt(np.mean(errors ** 2, axis=0)).tolist()}
    test = {"dates": date_list(targets[test_rows]), "origins": date_list(origins[test_rows]),
            "n": len(test_rows), "validation_windows": windows, "actual": test_actual.tolist(),
            "forecasts": {name: values.tolist() for name, values in test_forecasts.items()},
            "rankings": rankings, "strategies": strategies, "rw_rmse_pp": rw_rmse.tolist()}
    return {"validation": validation, "recent": recent, "test": test,
            "rankings": validation["rankings"], "selected": validation["selected"]}
