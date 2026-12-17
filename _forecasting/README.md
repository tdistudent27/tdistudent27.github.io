# US Treasury Yield Curve — Forecasting Lab

A static, automatically refreshed fixed-income research application integrated into the existing Jekyll/al-folio website at `/treasury-lab/`. The existing website's content, navigation visibility rules, photographs and CV are preserved. A new Projects entry links to the lab. No Python runs in the visitor's browser and there is no hosted backend.

## Approval state

The owner has approved committing and pushing the reviewed code. The work is prepared on `treasury-forecasting-lab`, keeping `main` unchanged because normal `main`/`master` pushes trigger the site's deployment workflow. Production publication and daily automation still require explicit approval; do not merge this branch into `main`, dispatch production workflows or enable the production variable as part of a review-only push. No deployment is needed to review the local application. The daily workflow's refresh and deployment jobs are gated by the repository variable `TREASURY_PRODUCTION_ENABLED == 'true'`. An unset variable disables both jobs, including when manually dispatched.

## Research source and methodology

The workflow checks out `tdistudent27/diebold_li_model` at full commit `d1d152a9dfaebde899b50e6f7895ddca552ffc2b` into `_research/`. The adapter imports `src.config`, `src.data_loader`, `src.diebold_li` and `src.forecasting` directly. It does not publish the research checkout, its exploratory notebooks or any local files. No local absolute path is embedded in the deployed code or workflow.

The research repository is private. Its checkout uses the website repository's Actions secret `TREASURY_RESEARCH_TOKEN`: a fine-grained personal access token restricted to `tdistudent27/diebold_li_model` with **Contents: Read-only** permission. The website checkout and update commits continue using the website's built-in `GITHUB_TOKEN`. Research checkout credentials are not persisted.

Preserved choices:

- Eight FRED Treasury constant-maturity series: DGS3MO, DGS6MO, DGS1, DGS2, DGS3, DGS5, DGS7 and DGS10, in their original order.
- Start date: 1990-01-01; daily complete-case filtering followed by each month's last available complete daily curve.
- Completed calendar months only. The current month is excluded even on its last calendar day. The monthly label is calendar month-end; the actual daily source date is exported separately.
- A gap in monthly data fails validation rather than compressing calendar time or interpolating data.
- Fixed λ = 0.0609, maturities in months, and monthly cross-sectional OLS factor estimation.
- Separate iterative AR(p) factor forecasts and joint iterative VAR(p) forecasts, p = 1–5; an intercept in each model; coefficients held fixed along each future trajectory.
- Horizons 1, 3, 6 and 12 months. The displayed intermediate monthly trajectory uses the same specification.
- Random walk on the actual observed yields, not on fitted Diebold–Li yields.
- Expanding-window historical evaluation beginning from an initial estimation endpoint of 2015-12-31. Forecasts are evaluated against actual yields.

`engine.py` calls the original forecasting functions for both historical evaluation and future factor paths. Additional fits with `statsmodels.AutoReg` and `VAR` export the actual coefficient estimates; their trajectories are numerically checked against the research functions. Export validation reconstructs every forecast from those coefficients and checks every yield against the factor-loadings identity.

The adapter's operational data validation is deliberately conservative: unique ordered dates, exact columns, finite complete observations, full monthly coverage, sufficient history, no future dates, broad plausibility bounds of −10% to 40%, monthly source observations within seven calendar days of month-end, and availability of the latest completed calendar month. A delayed or missing required month fails the update; it is not silently treated as fresh data.

The public FRED CSV endpoint requires no API key. Requests have a 30-second timeout and at most two retry attempts with bounded exponential backoff. The workflow has a 30-minute timeout.

## Rolling validation and forward test

The selection policy is implemented in `selection.py`; the pinned research forecasting functions remain unchanged. The initial coefficient-estimation sample is January 1990–December 2015. Every historical candidate forecast refits on the expanding history available at its own origin, using the existing iterative AR/VAR method. Coefficients remain fixed within each forecast path. The six-year validation window scores these genuinely out-of-origin candidate forecasts, rather than in-sample fitted yields.

At a decision origin t, validation includes target months from t−71 months through t, inclusive. A forecast can be scored only if its target has been observed by t. For each maturity and horizon separately, compare AR(1–5) and VAR(1–5) using RMSE on identical target dates. The combined selector excludes RW, while retaining it as a benchmark. Family selectors restrict the same comparison to AR or VAR. Lexical model ID breaks exact ties deterministically. No aggregate yield-curve score chooses an individual maturity's model.

The first test decision is December 31, 2021. Its calendar validation window is January 2016–December 2021. Its test targets are January, March, June and December 2022 for horizons of 1, 3, 6 and 12 months. In January 2022, the validation window moves to February 2016–January 2022, and the estimation history expands. This repeats monthly. An outcome from a previous test decision may enter a later validation window once observed; it never influences its own earlier choice. The most recent automatic forecast uses the same rule, not a separate full-history winner.

The window is fixed at **72 calendar months**, not necessarily 72 available forecast errors during initialization. With the first coefficient-estimation endpoint fixed at December 2015, the first validation window contains 72, 70, 67 or 61 scored forecasts for horizons 1, 3, 6 or 12. We do not backfill forecasts whose origin would precede that endpoint. All candidates share the same available rows, and every horizon eventually has 72. This distinction is exported and shown in the advanced explanation.

The test records every selected model, validation-window dates and sample size, predicted yield and realized error (actual minus predicted). Each strategy's RMSE is computed from the sequence of models actually selected at those origins, not from the latest selected specification retroactively applied to the test. Its RW benchmark uses exactly the same target dates. Fixed manually selected specifications can also be inspected on those dates; the interface distinguishes those descriptive records from the selection-rule test. Comparisons across different horizons need not use identical target dates and should not be interpreted as a controlled horizon comparison.

A separate **last 12 observed target months** ranking shows recent AR/VAR performance, with RW retained for comparison. It is diagnostic only. It does not change the six-year selector and does not predict which model will win in the coming year. Validation RMSE is used for selection and is not presented as an independent evaluation of the selected winner.

Chronology is checked within the latest downloaded FRED vintage. Historical revisions and original publication delays are not reconstructed. The protocol was specified after historical data were available: this is a chronological historical backtest, not an untouched prospective holdout. The original training/validation/test boundaries are therefore research design choices, not a claim of universal superiority or unbiased discovery across all possible protocols. No confidence intervals or significance claims are added. The simplified DM test is not displayed because it lacks an adjustment for correlated overlapping multistep losses.

## JSON contract and failure preservation

The engine publishes into `assets/treasury-lab/data/`:

- `manifest.json`: schema version, exact snapshot filename, SHA-256 checksum, last successful retrieval, last successful generation, monthly origin and latest complete daily date.
- `snapshot-<hash>.json`: configuration, source provenance, monthly observations and actual daily source dates, estimated factors and fitted curves, 12-month paths for all specifications, intercepts and AR coefficients or VAR matrices, historical candidate forecasts, current 72-month validation rankings, diagnostic 12-month rankings and a complete rolling-selection test audit.

Schema version 2 is required by the adapter and frontend; incompatible bundles fail explicitly.

Yields, factors, factor contributions and `rmse_pp` use percentage-point units; `rmse_bp = 100 × rmse_pp`. Expected yield change in basis points is `(forecast_yield − observed_yield) × 100`. The random walk exports no factor path or factor coefficients.

Snapshots are immutable and content-addressed. Generation happens in memory, and complete numerical validation precedes file writes. A temporary payload is atomically renamed, then the manifest is atomically replaced. Three recent snapshots are retained so an already-open client can finish loading an older manifest. The browser verifies SHA-256 and fails explicitly on a corrupted or unavailable bundle, without displaying invented fallback numbers.

In CI, a failed retrieval, model fit, validation or website build stops the job before committing updates or deploying. The previous repository snapshot and last successful Pages deployment remain valid. If a later push or deployment fails, the previous live Pages artifact remains available. Generation metadata is truthful: timestamps advance only after actual successful work. The frontend derives staleness from the current clock, so warnings still appear if the workflow stops running altogether.

Freshness warnings distinguish a retrieval older than 48 hours, a missing latest completed month, and a complete daily curve older than seven days. Weekends and holidays may legitimately separate the daily timestamp from the retrieval date.

## Free production architecture and required settings

After explicit production approval:

1. Keep the website repository public for GitHub Free standard-hosted Actions and Pages. The research repository can remain private: create a fine-grained personal access token with resource owner `tdistudent27`, **Only select repositories → diebold_li_model**, and **Repository permissions → Contents → Read-only**. Save it in the **website** repository under **Settings → Secrets and variables → Actions → Secrets → New repository secret**, named `TREASURY_RESEARCH_TOKEN`. Renew the token and update the secret before its expiration. No paid/larger runner, cloud server or paid API is required.
2. In the website repository's **Settings → Pages → Build and deployment**, select **GitHub Actions** as the source. The existing website deployment workflow is coordinated with the new daily workflow and also uses official Pages artifacts. The old `gh-pages` branch publisher is replaced in the prepared workflow; do not leave another independent Pages publisher running.
3. Enable Actions and allow the official checkout, setup-python, setup-node, setup-ruby, configure-pages, upload-pages-artifact and deploy-pages actions used in the workflows.
4. Ensure the `github-pages` environment permits the default branch. Respect any required deployment reviews.
5. Ensure repository rules permit the intended `github-actions[bot]` commits to `assets/treasury-lab/data/`. Do not bypass branch protection automatically. If rules require pull requests for every change, resolve that policy before enabling the updater.
6. Set the repository Actions variable `TREASURY_PRODUCTION_ENABLED` to the literal string `true` only after approval.
7. Run **Treasury Lab — daily refresh** manually for the first approved production update. Inspect its generated bundle, build and deployment result.
8. Enable GitHub Actions failure email/web notifications for the repository in your GitHub notification settings. Scheduled-workflow notification ownership depends on the cron editor or person who re-enables it. Notifications are native GitHub workflow-failure notifications, not an external email service. A failed refresh also produces an error annotation and job summary.

The daily schedule is 06:23 UTC, away from the beginning of an hour. It runs from the default branch and may be delayed or dropped by GitHub. Both Pages publishers use the concurrency group `pages-production` with `cancel-in-progress: false`. Source checkout occurs after obtaining that group; updates cannot race each other.

The daily workflow generates, validates, builds, commits real changes, uploads the artifact and deploys in the **same workflow run**. It does not depend on a `GITHUB_TOKEN` push triggering the separate website workflow. Normal human website pushes continue to build/deploy the full existing site through `deploy.yml` after Pages is configured for Actions.

### Scheduled-workflow inactivity and recovery

GitHub can disable a public scheduled workflow after 60 days without repository activity. Each successful daily run commits genuine retrieval/generation metadata and any data/forecast changes. These are useful recurring research updates, not empty keep-alive commits.

This is a mitigation, not a guarantee of perpetual operation. GitHub does not promise that artificial keep-alives ensure permanent availability, and a disabled workflow cannot reliably restart itself. Outages or failed runs can also prevent successful repository updates. Freshness warnings therefore continue to work independently of the schedule.

If the workflow is disabled, re-enable it in the Actions UI, then use **Run workflow**. Equivalent CLI recovery:

```sh
gh workflow enable treasury-refresh.yml
gh workflow run treasury-refresh.yml
```

The production variable must still be enabled. A manual dispatch is not a bypass of approval or branch/environment protections. Check notifications and the lab's freshness indicator periodically; no free GitHub-only scheduler provides an unconditional availability guarantee.

Official operational references:

- [Scheduled workflow behavior](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)
- [Disabling and enabling workflows](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/disable-and-enable-workflows)
- [GITHUB_TOKEN event behavior](https://docs.github.com/en/actions/concepts/security/github_token)
- [Custom Pages workflow configuration](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
- [Actions notifications](https://docs.github.com/en/subscriptions-and-notifications/how-tos/managing-github-actions-notifications)
- [Actions billing and public standard runners](https://docs.github.com/en/actions/concepts/billing-and-usage)
- [GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)

## Local generation, tests and preview

From the website checkout, with Python 3.11 and the site's existing Ruby/Jekyll dependencies:

```sh
git clone https://github.com/tdistudent27/diebold_li_model.git _research
git -C _research checkout d1d152a9dfaebde899b50e6f7895ddca552ffc2b
python3.11 -m venv .venv-treasury
.venv-treasury/bin/python -m pip install -r _forecasting/requirements.txt
.venv-treasury/bin/python -m unittest discover -s _forecasting/tests -v
.venv-treasury/bin/python _forecasting/generate.py
.venv-treasury/bin/python _forecasting/generate.py --validate-only
node --test _forecasting/tests/test_frontend.mjs
RUBYOPT=-EUTF-8 bundle exec jekyll build
.venv-treasury/bin/python _forecasting/check_build.py _site
python3 -m http.server 8765 --bind 127.0.0.1 --directory _site
```

Open `http://127.0.0.1:8765/treasury-lab/`. If reusing a separate local research checkout instead, set `TREASURY_RESEARCH_ROOT` to that checkout for the Python commands. GitHub Actions sets it to its own pinned checkout; the deployed website is independent of any local machine.

The pure Node tests exercise all 768 control combinations, basis-point conversion, reconstruction and freshness logic. Python tests exercise parity with the original AR/VAR functions across all maturities, lags and horizons, common-sample metrics, moving-window boundaries, maturity-specific selections, exclusion of expired and future errors, first/next test decisions, diagnostic-only recent winners, saved realized errors, missing observations, stale inputs, outages, corruption and atomic preservation.

Optional browser QA uses Playwright in headless mode. Install it in a development environment, then run:

```sh
python _forecasting/tests/browser_check.py --url http://127.0.0.1:8765 --executable /path/to/chrome
```

The browser test exercises 448 meaningful UI selections, responsive widths, theme changes, interactive education, coefficient displays, JSON export, stale snapshots and corrupted-payload rejection. It does not use native screen sharing or Computer Use.

Cloud execution and production deployment must be verified only after explicit approval; local tests and actionlint are not represented as an executed GitHub-hosted workflow.

## Academic reference and chart license

Diebold, F. X., and Li, C. (2006). Forecasting the term structure of government bond yields. *Journal of Econometrics*, 130(2), 337–364. https://doi.org/10.1016/j.jeconom.2005.03.005

The original article fixes λ and estimates monthly factors by OLS, but its empirical data and direct horizon-specific forecasting equations differ from this project's iterative FRED implementation. The website states those differences explicitly. The article itself is not redistributed.

Charts use the self-hosted Apache ECharts 5.6.0 distribution, under the Apache License 2.0. The distribution's license notice is preserved, and its license is included beside the library. No chart-service account or runtime CDN is required for the lab's functionality.
