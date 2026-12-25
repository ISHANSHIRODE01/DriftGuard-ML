# DriftGuard

Automated drift detection and gated model retraining, evaluated on a real
concept-drift benchmark against a no-retraining control.

[![CI](https://github.com/ISHANSHIRODE01/DriftGuard-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/ISHANSHIRODE01/DriftGuard-ML/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.14-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Client handover

Review the [release decision and operating procedures](docs/HANDOVER.md) before deploying.

## Web console

Start the [Next.js console](docs/WEB.md) to explore model performance, run predictions, compare CSVs and inspect the registry. The console uses the same FastAPI service as the existing dashboard. The saved demo works without a database.

## The problem

A deployed model does not fail loudly. It keeps returning predictions with
full confidence while the world underneath it changes, and nothing in the
serving stack notices. By the time a business metric moves, the model has been
wrong for weeks.

The benchmark monitors drift and performance, retrains challengers and
evaluates them on two subsequent batches. The live API records predictions
and delayed outcomes for monitoring. Retraining runs in the benchmark.

## Compare your CSVs

Launch `streamlit run dashboard/app.py` and choose **Compare CSVs**.
This workspace runs independently of the electricity demo and its FastAPI
service. **Try sample data** opens a synthetic customer activity project.
Visits and device mix shift while time spent stays relatively stable.

1. Name a project and upload a reference file and a recent file. Use UTF-8,
   comma-separated data with a header. Column order can differ.
2. Inspect the schema and quality summary. Blank cells count as missing.
   Check duplicate rows, constant columns, infinities and type changes.
   Exclude IDs, names and the outcome. Use the category override for codes.
3. Select **Compare datasets**. Choose an input to see the two distributions,
   the reason for its status and the size of the change.
4. Download a readable HTML report or JSON with histogram proportions.
   Use **Manage project** to replace only the incoming data or remove the project.
   Download first because replacement clears the current comparison.

Each session holds up to five projects in server memory. Reloading, disconnecting
or restarting the server can end the session. There is no account-based storage.
Uploads are never written by this workspace to the shared registry or used for
training. Use non-sensitive data. Report files can contain category values and
column names. Limit each CSV to 2 MB, 60 columns, 20,000 rows and 200,000 cells.

A flag requires both p below 0.05 and PSI at least 0.10. Numeric comparisons
use a two-sample KS test and shared reference quantile bins (exact values for
small discrete sets). Categorical comparisons use chi-square and category
shares. Missing observations are excluded per feature. The report skips tests
with fewer than 20 usable values per side, incompatible types, timestamps,
more than 50 categories or expected category counts below five. These are
exploratory checks without multiple-testing adjustment. They cannot establish
a loss of accuracy or a change in the relationship between inputs and outcomes.

## Next-interval forecasting study

[Methods and measured results](docs/FORECASTING.md) compare seven policies
on two future outcomes using five chronological folds. Run
`python -m experiments.forecast` after downloading ELEC2 with
`python -m scripts.download_data`. The experiment writes to
`artifacts/forecast/` and never touches the serving registry.

The deployed dashboard and the results below still classify the **current**
price relative to the prior day. They require different inputs from the
forecasting study. The two sets of scores answer different questions.

## Reproduce the current-price benchmark

Use Python 3.14 from the project root. Windows PowerShell setup

```powershell
python -m venv venv
venv\Scripts\python -m pip install -r requirements-windows.lock
venv\Scripts\python -m scripts.local
```

On Linux use the pinned direct dependencies in requirements.txt and run
`python -m scripts.local` inside the virtual environment. Run
`python -m pytest -q` to check the implementation.

The first launch downloads ELEC2 if needed, applies Alembic migrations,
trains and verifies a champion, then starts the [dashboard](http://127.0.0.1:8511)
and [API](http://127.0.0.1:8011/docs). Restarting reuses the existing champion.
Local secrets live in ignored `.local/keys.json`. Keep this file private.
The launcher uses a separate database and artifact directory. Earlier unsigned
models require retraining. Keep the old store for historical comparisons.

## Measured results

Windows, Python 3.14, 45,312 ELEC2 rows, 31 complete chronological batches
of 1,440 observations, 672 trailing rows excluded. Three batches initialize the
models and the following 28 measure performance.

| Mean across batches | Frozen control | Two-batch gate |
|---|---:|---:|
| Positive-class F1 | 0.4527 | 0.5552 |
| Accuracy | 0.6991 | 0.6976 |

The gate promoted 5 of 12 candidates. F1 improved by about 22.6% relative to
the control. Accuracy fell slightly. The previous single-batch implementation
achieved 0.5806 F1 locally. More selective promotion reduced model changes
and also reduced benchmark performance. Historical figures under reports/
describe that earlier policy. Regenerate the current output with the benchmark commands above.

## Policy and limits

Numeric features require KS p below 0.05 and PSI at least 0.10. Low-cardinality
features use chi-square with PSI. A drift share of at least half or an accuracy
drop above five percentage points can trigger retraining. A second comparison
against the initial reference raises an alert after two consecutive drift flags.

Candidates train on earlier history. Two consecutive unseen batches must each
show nonnegative accuracy gains. The mean paired gain must have a positive
2.5th percentile across 2,000 within-batch bootstrap replicates of roughly
one-day blocks. This heuristic assumes local dependence and does not correct
for repeated selection. The SQL prediction row identifies the serving model.
The CSV champion version reflects the state after the decision.

## Operations

* Use X-API-Key with DG_API_KEY for predictions, monitoring, metrics and labels.
  GET /livez and /health are public. GET /readyz verifies the champion.
* POST /predict accepts 1–512 records using the documented OpenAPI fields.
  Keep each prediction_id. POST /labels/{prediction_id} accepts
  `{"label":1}` or `{"label":0}`. Replays are idempotent. Conflicts return 409.
  GET /operations reports per-version accuracy, pending outcomes, label
  freshness, drift alerts, artifact digest and recent promotion history.
  The dashboard flags labels older than 24 hours on refresh.
* POST /rollback also requires X-Admin-Key with DG_ADMIN_KEY and a body such
  as `{"version":1,"reason":"restore baseline"}`. Only a previously promoted
  model with a valid signed manifest can be restored. Refresh the dashboard.
* The API emits request and trace IDs, JSON access events and Prometheus
  request counts. The default DG_RATE quota is 120 requests per process per
  minute, shared by all authenticated callers. Traces stay local without an exporter.
* The benchmark assumes immediate labels. Live delayed outcomes feed monitoring.
  They do not automatically start training. The dashboard is a trusted local
  interface. Keep it behind access controls before any shared deployment.

## Docker Compose

Stop the native launcher first. Supply five separate persistent random hex
values in an ignored .env file for DG_DB_PASSWORD, DG_API_KEY, DG_ADMIN_KEY,
DG_SIGNING_KEY, BETTER_AUTH_SECRET. Use at least 32 random bytes each. Run
`docker compose up --build`. The bootstrap service migrates PostgreSQL,
downloads and trains on first use, and verifies signed model bytes. Persist
the pgdata and models volumes together with the signing secret. The first
run requires internet access. MLflow logging is opt-in via DG_MLFLOW=1.

Run `python -m scripts.smoke` with DG_API_KEY exported to exercise the local
services. This writes one prediction. Back up the database and artifact store
before migration. Schema downgrade via `python -m alembic downgrade base`
removes the operational tables and their contents. Model rollback is separate.
The previous Render template lacks the required initialization and storage.

## Standalone dashboard

Run Streamlit from the repository root with
`streamlit run dashboard/app.py`. The legacy Render entry point
`dashboard/dashboard.py` also works. Without a reachable monitoring service
the dashboard displays a labeled ELEC2 demo. It evaluates custom inputs
using saved numeric trees in `dashboard/forest.npz` and reads historical
metrics from `dashboard/benchmark.json`. Live results and rollback require
a connection. The dashboard does not need database credentials.

For connected mode set `DG_API_URL` to the running API base URL and
`DG_API_KEY` to its matching client key. Check Live for connection errors.
To regenerate the demo from a verified ELEC2 benchmark registry, run
`python -m scripts.export_demo` with its database and signing key configured.
Only use a registry approved for public distribution.

## PostgreSQL restart recovery

Set DATABASE_URL on the API service to the private PostgreSQL URL. Start with
`python -m scripts.bootstrap && uvicorn src.api.app:app --host 0.0.0.0 --port $PORT`.
The first boot on an empty database trains the benchmark. Switching databases
does not copy existing SQLite observations. Export any needed history first.

PostgreSQL saves a compressed copy of each promoted model and its signed
manifest in the promotion transaction. On subsequent starts, bootstrap
checks these archives and restores missing serving files before readiness.
Rejected candidates are not archived. Keep DG_SIGNING_KEY, DG_ARTIFACTS
and the model runtime compatible across deploys. Older registries require
the original signed files for the initial archive backfill. A missing or
invalid archive without valid source files requires recovery from backup.
SQLite deployments still require persistent local model storage.

## Interrupted benchmark recovery

Bootstrap checks for consecutive batch indices 3 through 30. With a partial
standard ELEC2 run, it restores the promoted forest, its reference window,
the cooldown and any pending two-batch comparison. It continues at the first
missing batch and verifies completeness before starting the API. Keep the
same dataset, model settings, signing key and artifact directory. Conflicting
scores, unexpected promotions or gaps need operator review. Do not reset the
registry. Recovery updates database metrics, not local CSV/JSON reports.

In connected mode, Predict previews are read-only. Save prediction scores the
inputs again with the active model and creates a pending observation. Use Live
in the same browser session to submit the verified outcome. The shared metrics
include user submissions. These labels do not trigger benchmark retraining.
Keep the prediction ID for API-based outcome submission after closing the tab.
