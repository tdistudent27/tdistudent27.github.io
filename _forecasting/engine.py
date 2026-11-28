"""Publication adapter around the pinned, unmodified Diebold-Li research engine."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pandas_datareader.fred import FredReader
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.api import VAR

RESEARCH_COMMIT = "d1d152a9dfaebde899b50e6f7895ddca552ffc2b"
RESEARCH_REPOSITORY = "tdistudent27/diebold_li_model"
research_root = Path(os.environ.get("TREASURY_RESEARCH_ROOT", "_research")).resolve()
sys.path.insert(0, str(research_root))

from src.config import (  # noqa: E402
    SERIES, MATURITIES, TAU, LAMBDA_NS, START_DATE, INITIAL_TRAIN_END,
    FORECAST_HORIZONS, AR_LAG_ORDERS, VAR_LAG_ORDERS,
)
from src.data_loader import to_monthly_end  # noqa: E402
from src.diebold_li import diebold_li_loadings, fit_diebold_li_betas_over_time  # noqa: E402
from src.forecasting import (  # noqa: E402
    expanding_window_ar_forecasts, expanding_window_var_forecasts,
    expanding_window_random_walk_forecasts, fit_ar_and_forecast_horizon,
    fit_var_and_forecast_horizon,
)

FACTOR_NAMES = ["beta1_level", "beta2_slope", "beta3_curvature"]
from selection import MODEL_IDS, POLICY, analyze_forecasts, select_model

SCHEMA_VERSION = 2


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def dates(index):
    return pd.DatetimeIndex(index).strftime("%Y-%m-%d").tolist()


def canonical_bytes(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


def fingerprint(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def retrieve_daily(as_of):
    """Public FRED CSV access: no API key; bounded timeout and retries."""
    retry = Retry(total=2, connect=2, read=2, status=2, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], respect_retry_after_header=False)
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        raw = FredReader(list(SERIES.values()), start=START_DATE, end=as_of,
                         session=session, retry_count=0, timeout=30).read()
    return raw.rename(columns={v: k for k, v in SERIES.items()})


def prepare_daily(raw, as_of, require_current=True):
    """Preserve complete-case daily filtering and last-observation monthly sampling."""
    cutoff = pd.Timestamp(as_of).normalize()
    if list(raw.columns) != MATURITIES:
        raise ValueError("FRED columns or order differ from the research configuration")
    if raw.empty or not isinstance(raw.index, pd.DatetimeIndex):
        raise ValueError("Empty data or invalid date index")
    if raw.index.has_duplicates or not raw.index.is_monotonic_increasing:
        raise ValueError("Daily dates must be unique and increasing")
    if raw.index.max() > cutoff or raw.index.min() < pd.Timestamp(START_DATE):
        raise ValueError("Daily dates fall outside the requested interval")
    daily = raw.apply(pd.to_numeric, errors="raise").dropna()
    if daily.empty or not np.isfinite(daily.to_numpy()).all():
        raise ValueError("No finite complete-case daily observations")
    if ((daily < -10) | (daily > 40)).any().any():
        raise ValueError("Treasury yields outside validation bounds; investigate source")
    monthly = to_monthly_end(daily, as_of=cutoff)
    if monthly.empty:
        raise ValueError("No completed monthly observations")
    expected = pd.date_range(START_DATE, monthly.index[-1], freq="ME")
    if not monthly.index.equals(expected):
        raise ValueError("Missing monthly observation; refusing to compress calendar time")
    if len(monthly.loc[:INITIAL_TRAIN_END]) < 100 or len(monthly.loc[INITIAL_TRAIN_END:]) < 25:
        raise ValueError("Insufficient estimation or evaluation history")
    source_dates = daily.index.to_series().resample("ME").last().reindex(monthly.index)
    if ((monthly.index - pd.DatetimeIndex(source_dates)).days > 7).any():
        raise ValueError("A monthly source observation is too far from month-end")
    expected_origin = cutoff.replace(day=1) - pd.Timedelta(days=1)
    if require_current and monthly.index[-1] != expected_origin:
        raise ValueError("Latest completed month is unavailable; preserving last valid snapshot")
    return daily, monthly, source_dates


def evaluate(monthly, betas, loadings):
    results = {}
    for h in FORECAST_HORIZONS:
        predictions = {}
        for family, lag_orders, function in (
            ("AR", AR_LAG_ORDERS, expanding_window_ar_forecasts),
            ("VAR", VAR_LAG_ORDERS, expanding_window_var_forecasts),
        ):
            for p in lag_orders:
                factors = function(betas, INITIAL_TRAIN_END, horizon=h, lag_order=p)
                predictions[f"{family}{p}"] = pd.DataFrame(
                    factors.to_numpy() @ loadings.T, index=factors.index, columns=MATURITIES)
        predictions["RW"] = expanding_window_random_walk_forecasts(monthly, INITIAL_TRAIN_END, h)
        common = monthly.index
        for frame in predictions.values():
            common = common.intersection(frame.index)
        if len(common) < 24:
            raise ValueError("Too few common evaluation dates")
        actual = monthly.loc[common].to_numpy()
        forecast_arrays = {name: frame.loc[common].to_numpy() for name, frame in predictions.items()}
        if not all(np.isfinite(a).all() for a in forecast_arrays.values()):
            raise ValueError("Non-finite historical forecasts")
        origins = monthly.index[monthly.index.get_indexer(common) - h]
        analysis = analyze_forecasts(common, origins, actual, forecast_arrays, monthly.index[-1], MATURITIES)
        results[str(h)] = {
            "dates": dates(common), "origins": dates(origins), "n": len(common),
            "actual": actual.tolist(), "forecasts": {k: v.tolist() for k, v in forecast_arrays.items()},
            **analysis,
        }
    return results


def latest_models(monthly, betas, loadings):
    models = {}
    for family in ("AR", "VAR"):
        for p in range(1, 6):
            if family == "AR":
                fitted = [AutoReg(betas[col], lags=p, trend="c").fit() for col in FACTOR_NAMES]
                coefficients = {
                    "intercepts": [float(f.params.iloc[0]) for f in fitted],
                    "ar": [f.params.iloc[1:].tolist() for f in fitted],
                    "orientation": "ar[factor][lag]; factor order: level, slope, curvature",
                }
                path = np.array([[fit_ar_and_forecast_horizon(betas[col], step, p)
                                  for col in FACTOR_NAMES] for step in range(1, 13)])
                reference = np.column_stack([f.forecast(12).to_numpy() for f in fitted])
            else:
                fitted = VAR(betas).fit(maxlags=p)
                coefficients = {
                    "intercepts": fitted.intercept.tolist(), "var": fitted.coefs.tolist(),
                    "orientation": "var[lag][output factor][input factor]; factor order: level, slope, curvature",
                }
                path = np.array([fit_var_and_forecast_horizon(betas, step, p).to_numpy()
                                 for step in range(1, 13)])
                reference = fitted.forecast(betas.to_numpy()[-p:], steps=12)
            np.testing.assert_allclose(path, reference, rtol=1e-9, atol=1e-10)
            models[f"{family}{p}"] = {"family": family, "lag": p, "coefficients": coefficients,
                                      "factor_path": path.tolist(), "yield_path": (path @ loadings.T).tolist()}
    models["RW"] = {"family": "RW", "lag": None, "coefficients": None,
                    "factor_path": None, "yield_path": np.tile(monthly.iloc[-1].to_numpy(), (12, 1)).tolist()}
    return models


def build_snapshot(raw, as_of, retrieved_at, research_commit=RESEARCH_COMMIT, require_current=True):
    daily, monthly, source_dates = prepare_daily(raw, as_of, require_current)
    betas = fit_diebold_li_betas_over_time(monthly, TAU, LAMBDA_NS).asfreq("ME")
    loadings = diebold_li_loadings(TAU, LAMBDA_NS)
    observed = {"dates": dates(monthly.index), "source_dates": dates(source_dates),
                "yields": monthly.to_numpy().tolist(), "factors": betas.to_numpy().tolist(),
                "fitted_yields": (betas.to_numpy() @ loadings.T).tolist()}
    evaluation = evaluate(monthly, betas, loadings)
    models = latest_models(monthly, betas, loadings)
    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "meta": {"retrieved_at": retrieved_at, "generated_at": utc_now(), "as_of": str(pd.Timestamp(as_of).date()),
                 "latest_daily_date": str(daily.index[-1].date()),
                 "latest_daily_yields": daily.iloc[-1].tolist(),
                 "origin": str(monthly.index[-1].date()), "origin_source_date": str(source_dates.iloc[-1].date()),
                 "estimation_start": str(monthly.index[0].date()), "estimation_n": len(monthly),
                 "initial_train_end": INITIAL_TRAIN_END, "research_repository": RESEARCH_REPOSITORY,
                 "research_commit": research_commit, "input_fingerprint": fingerprint(observed),
                 "vintage_policy": "Latest available FRED vintage; historical simulations are not real-time vintage tests.",
                 "selection_policy": "Rolling 72-month validation; decisions from December 2021; last-12-month rankings are diagnostic only."},
        "config": {"maturities": MATURITIES, "tau_months": TAU, "lambda": LAMBDA_NS,
                   "horizons": FORECAST_HORIZONS, "lags": list(range(1, 6)),
                   "factor_names": FACTOR_NAMES, "loadings": loadings.tolist(),
                   "selection": POLICY,
                   "units": "Yields, factors, contributions and RMSE are percentage points; 1 percentage point = 100 basis points."},
        "observations": observed,
        "target_dates": dates(pd.date_range(monthly.index[-1] + pd.offsets.MonthEnd(1), periods=12, freq="ME")),
        "models": models, "evaluation": evaluation,
    }
    validate_snapshot(snapshot)
    return snapshot


def validate_snapshot(snapshot):
    """Reject incomplete, inconsistent or corrupted bundles before publishing."""
    canonical_bytes(snapshot)  # Disallow NaN/Infinity anywhere.
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported snapshot schema")
    cfg, obs, meta = snapshot["config"], snapshot["observations"], snapshot["meta"]
    if cfg["maturities"] != MATURITIES or cfg["tau_months"] != TAU or cfg["lambda"] != LAMBDA_NS:
        raise ValueError("Research configuration changed")
    if cfg.get("selection") != POLICY:
        raise ValueError("Unexpected rolling-selection policy")
    idx = pd.DatetimeIndex(obs["dates"])
    expected = pd.date_range(START_DATE, idx[-1], freq="ME")
    if not idx.equals(expected) or len(idx) != meta["estimation_n"] or dates(idx)[-1] != meta["origin"]:
        raise ValueError("Invalid monthly calendar")
    if meta["origin"] >= str(pd.Timestamp(meta["as_of"]).replace(day=1).date()):
        raise ValueError("Incomplete current month leaked into estimation")
    loadings = diebold_li_loadings(TAU, LAMBDA_NS)
    np.testing.assert_allclose(cfg["loadings"], loadings)
    np.testing.assert_allclose(np.array(obs["factors"]) @ loadings.T, obs["fitted_yields"], atol=1e-10)
    if fingerprint(obs) != meta["input_fingerprint"]:
        raise ValueError("Input fingerprint mismatch")
    if set(snapshot["models"]) != {*MODEL_IDS, "RW"}:
        raise ValueError("Missing model specification")
    expected_targets = dates(pd.date_range(idx[-1] + pd.offsets.MonthEnd(1), periods=12, freq="ME"))
    if snapshot["target_dates"] != expected_targets:
        raise ValueError("Invalid forecast target calendar")
    for name, model in snapshot["models"].items():
        yields = np.array(model["yield_path"])
        if yields.shape != (12, 8) or not np.isfinite(yields).all():
            raise ValueError("Invalid forecast curve dimensions or values")
        if name == "RW":
            if model["factor_path"] is not None or model["coefficients"] is not None:
                raise ValueError("Random walk must not claim factor dynamics")
            np.testing.assert_allclose(yields, np.tile(obs["yields"][-1], (12, 1)))
            continue
        path = np.array(model["factor_path"])
        np.testing.assert_allclose(path @ loadings.T, yields, atol=1e-10)
        history = list(np.array(obs["factors"])[-model["lag"]:])
        coeff = model["coefficients"]
        for step in range(12):
            value = np.array(coeff["intercepts"])
            for lag in range(model["lag"]):
                if model["family"] == "AR":
                    value = value + np.array(coeff["ar"])[:, lag] * history[-lag - 1]
                else:
                    value = value + np.array(coeff["var"])[lag] @ history[-lag - 1]
            np.testing.assert_allclose(value, path[step], rtol=1e-8, atol=1e-9)
            history.append(value)
    for h in FORECAST_HORIZONS:
        ev = snapshot["evaluation"][str(h)]
        eidx = pd.DatetimeIndex(ev["dates"])
        expected_idx = idx[idx.get_loc(pd.Timestamp(INITIAL_TRAIN_END)) + h:]
        if not eidx.equals(expected_idx) or ev["n"] != len(expected_idx):
            raise ValueError("Historical evaluation calendar or sample size mismatch")
        positions = idx.get_indexer(eidx)
        if ev["origins"] != dates(idx[positions - h]):
            raise ValueError("Historical forecast origin mismatch")
        actual = np.array(ev["actual"])
        np.testing.assert_allclose(actual, np.array(obs["yields"])[positions])
        for name in [*MODEL_IDS, "RW"]:
            values = np.array(ev["forecasts"][name])
            if values.shape != actual.shape:
                raise ValueError("Candidates do not share a common evaluation sample")
        np.testing.assert_allclose(ev["forecasts"]["RW"], np.array(obs["yields"])[positions - h])
        expected_analysis = analyze_forecasts(eidx, ev["origins"], actual,
                                             {k: np.array(v) for k, v in ev["forecasts"].items()},
                                             meta["origin"], MATURITIES)
        for key, value in expected_analysis.items():
            if canonical_bytes(value) != canonical_bytes(ev[key]):
                raise ValueError(f"Rolling selection or evaluation mismatch: {key}")


def publish_bundle(snapshot, output):
    """Immutable content-addressed snapshot, followed by atomic manifest replacement."""
    validate_snapshot(snapshot)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    payload = canonical_bytes(snapshot)
    checksum = hashlib.sha256(payload).hexdigest()
    name = f"snapshot-{checksum[:20]}.json"
    manifest = {"schema_version": SCHEMA_VERSION, "snapshot": name, "sha256": checksum,
                **{k: snapshot["meta"][k] for k in ("retrieved_at", "generated_at", "origin", "latest_daily_date")}}
    temporary = output / f".{name}.tmp"
    temporary.write_bytes(payload)
    os.replace(temporary, output / name)
    temporary_manifest = output / ".manifest.json.tmp"
    temporary_manifest.write_bytes(canonical_bytes(manifest))
    os.replace(temporary_manifest, output / "manifest.json")
    # Retain the previous snapshot for clients holding an older manifest.
    previous = sorted(output.glob("snapshot-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in previous[3:]:
        old.unlink()
    return manifest


def validate_bundle(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported manifest schema")
    name = manifest["snapshot"]
    if Path(name).name != name or not name.startswith("snapshot-") or not name.endswith(".json"):
        raise ValueError("Invalid snapshot filename")
    payload = (output / name).read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["sha256"]:
        raise ValueError("Snapshot checksum mismatch")
    snapshot = json.loads(payload)
    validate_snapshot(snapshot)
    for key in ("retrieved_at", "generated_at", "origin", "latest_daily_date"):
        if manifest[key] != snapshot["meta"][key]:
            raise ValueError("Manifest and snapshot metadata disagree")
    return snapshot
