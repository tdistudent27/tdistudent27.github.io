# Local validation record

Executed on 28 November 2026. This is a record of completed local checks, not a claim that a GitHub-hosted workflow or production deployment has run.

## Data and provenance

- The 28-page local Diebold–Li paper was read, including its factor equation, fixed-decay discussion, empirical dataset and direct forecasting equations. Relevant equation/figure pages were rendered for inspection.
- The adapter imports the unchanged research implementation pinned at `d1d152a9dfaebde899b50e6f7895ddca552ffc2b`.
- An actual public FRED retrieval and full generation completed in a clean Python 3.11 environment with the exact pinned dependencies.
- Last successful retrieval: `2026-11-28T17:34:09Z`.
- Source model forecasts generated: `2026-11-28T17:34:17Z`.
- Rolling-selection snapshot generated: `2026-11-28T18:58:33Z`, reusing identical saved observations and candidate forecasts; no new FRED retrieval was claimed.
- Latest complete daily curve: `2026-11-25`.
- Monthly forecast origin: `2026-10-31`; actual daily observation behind it: `2026-10-30`.
- Estimation observations: 442 completed months, January 1990 through October 2026.
- Candidate historical forecast counts: 130 at one month, 128 at three months, 125 at six months, 119 at twelve months.
- Rolling-selection test counts: 58 at one month (January 2022 onward), 56 at three months (March 2022 onward), 53 at six months (June 2022 onward), 47 at twelve months (December 2022 onward); all end in October 2026.
- Current selection window: November 2020–October 2026, 72 target months. Recent diagnostic window: November 2025–October 2026, 12 target months.

## Executed checks

| Check | Result |
|---|---|
| Original research unit tests | 7 passed |
| Python adapter and rolling-selection tests in the clean production environment | 19 passed |
| Node frontend logic tests | 4 passed, including 768 parameter combinations |
| Actual headless Chrome UI selections | 448 meaningful combinations matched exported yields, model choices, RMSE scores, score differences and plotted curve values |
| Forecast reconstruction | All factors, coefficients, paths, maturities and horizons validated |
| Historical rankings and best-lag selection | Independently recomputed per maturity/horizon for the rolling 72-month and diagnostic 12-month windows |
| Rolling selector chronology | Future outcomes and expired errors cannot affect the applicable choice; validation moves one month at each origin, with only matured targets |
| Historical error audit | All 96 selection-rule RMSE values independently recomputed from individual saved predictions; benchmark errors checked on matching dates |
| Interactive historical example | First/last forecast values, error direction, Previous/Next buttons and slider boundaries checked in Chrome |
| Missing observations, unavailable month, FRED outage | Tested; invalid updates rejected |
| Snapshot corruption and NaN handling | Tested; corruption rejected and previous valid manifest preserved |
| Browser data failure and stale-data states | Tested; explicit failure without fake results, and stale valid results with warning |
| Interactive charts, education sliders, equations, coefficient matrices, downloads and time ranges | Executed in Chrome |
| Responsive layouts | Checked at 375, 768 and 1440 CSS pixels; no page-level horizontal overflow |
| Theme | Light and dark screenshots inspected |
| Complete actual Jekyll website build | Passed with UTF-8 enabled for Ruby |
| Exact generated Pages artifact | Validated payload checksum, mathematical invariants, required assets and tooling exclusions |
| Both coordinated GitHub workflow files | Passed actionlint 1.7.7 locally |
| Git diff whitespace check | Passed |
| Existing website source preservation | 402 original tracked files checked; 399 unchanged, with only deployment YAML, ignore rules and build exclusions modified |

The existing Jekyll build emits non-fatal Sass deprecation warnings and an existing scholarly citation-count fetch warning. These do not prevent the build. Existing website content was not edited to suppress them.

## Not executed or enabled

- Commit and push for code review are approved. The review branch is `treasury-forecasting-lab`; production deployment and daily automation remain unapproved.
- No GitHub Actions dispatch, repository settings update or production deployment was performed. A push to this review branch does not match the website deployment workflow’s `main`/`master` push trigger.
- The default-off production repository-variable gate remains in place. Actual GitHub-hosted execution, token permissions, branch protection, Pages environment rules and notification delivery require owner configuration and an approved first production run.
- FRED outage tests simulate a connection failure; they do not deliberately disrupt FRED.
- Sequential selection avoids observation look-ahead within the current downloaded vintage. Historical FRED-vintage revision bias remains disclosed.

The review server serves the built application at `http://127.0.0.1:8765/treasury-lab/`. Source setup and recovery procedures are in `_forecasting/README.md`.
