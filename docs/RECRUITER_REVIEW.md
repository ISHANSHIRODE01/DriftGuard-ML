# DriftGuard-ML — Engineering Review

> Historical review before the engineering upgrades. See the [current README](../README.md) for updated results, operating instructions and limitations.

Review perspective: MAANG-style screening for an entry-level ML/platform engineering role.

## Implementation update

This review records the original state. See README.md for the revised two-batch gate,
local ports, credential setup, delayed outcomes and measured trade-offs. The old
workflow was a template under ci/. The new workflow is in .github/workflows.
Docker and PostgreSQL still need integration verification.

## Executive verdict

**Promising and interview-worthy, but not production-ready.** The project demonstrates better engineering judgment than a typical portfolio model because it compares against a frozen baseline, preserves temporal ordering, uses a challenger promotion gate, records feature-level evidence, and states limitations openly.

The strongest story is the ELEC2 result. DriftGuard raised mean minority-class F1 from 0.4527 to 0.5806 while mean accuracy moved only from 0.6991 to 0.7062. That shows why metric selection matters. The repository also records 12 retraining triggers, 7 promotions, and 5 rejected challengers.

The project currently reads as a well-designed research prototype. A recruiter will ask whether the system can be reproduced, deployed from a clean checkout, operated safely, and trusted when labels arrive late. Those answers need more implementation evidence.

## What passes well

### Product and problem framing

- The problem is concrete: detect distribution or performance degradation and decide when to retrain.
- ELEC2 is a real chronological concept-drift benchmark rather than synthetic noise.
- The static no-retraining baseline makes the reported improvement meaningful.
- The README explains the counter-intuitive result that accuracy hides minority-class collapse.
- `docs/INTERVIEW_PREP.md` gives a coherent explanation of the design trade-offs.

### ML and experimentation

- Batches remain chronological. The training validation slice is the recent tail instead of a random split.
- The detector separates statistical significance from effect size with KS/chi-square plus PSI.
- The monitored feature list explicitly excludes calendar fields that would create predictable false alarms.
- Retraining uses a bounded recent window.
- Challengers are compared with the incumbent on the same incoming batch before promotion.
- The experiment includes rejected challengers instead of hiding failed attempts.
- The experiment stores predictions, drift runs, per-feature results and model versions in a normalized schema.

### Software engineering

- The repository has a clear `src` layout with detector, pipeline, model, API, database and dashboard boundaries.
- Type annotations and dataclasses make the core flow readable.
- The API validates individual feature ranges with Pydantic.
- The database has useful relationships, indexes and uniqueness constraints.
- The model artifact is persisted and loaded by version.
- The CI workflow runs tests across Python 3.10, 3.11 and 3.12 and includes a drift smoke test.
- The current local run produced a working API, dashboard, champion model and reports.

## Issues a strong reviewer will notice

Severity uses **P0** for release blockers, **P1** for important engineering gaps and **P2** for polish.

### P0 — clean deployment does not create a usable system

`docker-compose.yml` starts Postgres, the API and Streamlit, but it never runs `download_data.py` or `experiments/run_experiment.py`. A clean `docker compose up --build` therefore starts an API with an empty registry and no champion model. `/health` works, but `/predict` returns a 503 until a separate undocumented pipeline step is run.

The Dockerfile copies `src`, `experiments`, `scripts` and `dashboard`, but it does not copy a generated model or a bootstrap artifact. There is also no migration/init job and no pipeline service.

**Fix:** add an explicit `bootstrap` or `train` service with an idempotent command, persist artifacts and the database, and make the API readiness check fail when no champion is available. Document the exact clean-checkout path.

### P0 — production artifact and registry consistency are not proven

The API loads the artifact path from the database. A database row can point to a missing or stale artifact. There is no checksum, artifact URI, model signature, schema version, or compatibility check before loading.

**Fix:** store a content hash, feature schema, training data window, code version and model package version with each model. Verify the hash and signature before promotion and on API startup.

### P1 — promotion logic needs statistical confidence

The promotion margin is a hand-tuned one percentage point and is evaluated on one batch. A one-batch win can be sampling noise. The code does not report confidence intervals, repeated-window performance, cost-sensitive metrics, calibration or a minimum sample policy.

**Fix:** use a confidence interval or paired bootstrap over predictions, define a minimum practical improvement, compare several recent windows, and include precision, recall, F1, ROC-AUC, PR-AUC and calibration where relevant.

### P1 — late labels and online operation are not implemented

The monitor evaluates accuracy and F1 immediately for each batch. Real production labels are often delayed, missing or corrected. The code assumes labels arrive with the feature batch.

**Fix:** separate prediction ingestion from outcome ingestion. Add prediction IDs, label timestamps, delayed evaluation windows, missing-label handling and a proxy-signal path.

### P1 — moving reference can absorb gradual drift

After promotion, the reference window follows the new champion training window. Gradual drift can therefore become the new normal without an independent baseline or alert history.

**Fix:** retain a fixed governance baseline alongside the adaptive reference, expose both comparisons, and alert on sustained cumulative movement.

### P1 — detector calibration is incomplete

- P-values are not corrected for multiple comparisons.
- PSI thresholds and bins are conventional constants rather than calibrated against historical false-positive rates.
- Numeric low-cardinality columns are routed to chi-square based on cardinality alone.
- Missingness drift is not separately monitored.
- The system has no seasonality-aware or cyclical comparison strategy.

**Fix:** calibrate thresholds on a stable historical period, report missingness, use explicit feature metadata for categorical/numeric treatment, consider false-discovery control, and test seasonal baselines.

### P1 — API operational hardening is missing

- No authentication or authorization protects prediction and monitoring endpoints.
- No request IDs, structured logs, metrics, tracing or rate limits exist.
- No readiness endpoint distinguishes database readiness from model readiness.
- `/predict` does not reject an empty record list with a clear 4xx response.
- Model loading and prediction failures are not mapped to a stable error contract.
- The API has no concurrency or load test.

**Fix:** add `/livez` and `/readyz`, authentication, structured logs, OpenTelemetry/Prometheus metrics, request limits, clear error schemas, and load tests.

### P1 — database and deployment concerns

- `Base.metadata.create_all` is used instead of migrations.
- Docker Compose contains default database credentials in source.
- The MLflow SQLite file is not clearly persisted or exposed.
- The Render definition deploys only the API, while the dashboard is omitted.
- There is no backup/restore story or retention policy.
- Concurrent `next_version()` and promotion operations are not demonstrated under multiple writers.

**Fix:** use Alembic migrations, secret injection, persistent volumes, explicit dashboard deployment, database backups, and transaction/concurrency tests.

### P1 — reproducibility gaps

- `requirements.txt` uses ranges rather than a lock file or hashes.
- The project supports Python >=3.10 but CI only covers 3.10–3.12. The current Windows run on Python 3.14 exposed assumptions outside CI.
- The test suite writes to `/tmp/dg_test_artifacts`, which fails on Windows. Five tests failed locally for this portability issue.
- The experiment depends on external data download and MLflow initialization without a cached fixture or offline mode.
- Generated reports were modified by running the experiment, making it unclear which files are source artifacts and which are generated outputs.

**Fix:** use `tmp_path` in tests, add Windows CI or document supported platforms, pin dependencies with a lock file, add a small deterministic fixture, and separate generated output directories from committed reference reports.

### P2 — test coverage and quality

- The tests cover detector behavior and pipeline invariants well, but API endpoint tests, dashboard tests, artifact corruption, schema evolution, empty inputs, missing labels, concurrent promotion, and model-loading failures are absent.
- The CI lint job only selects a small subset of Ruff rules.
- There are no coverage thresholds, mutation tests, property tests or performance budgets.
- There is no test for the Docker image or a clean `docker compose` smoke test.

**Fix:** add an API contract suite, integration tests against SQLite/Postgres, a Docker smoke job, coverage reporting, property tests for PSI and detector invariants, and a small performance benchmark.

### P2 — dashboard is a monitoring view, not an operations console

The dashboard presents timeline, model and drift information, but it does not show alert state, label freshness, model health, artifact integrity, current reference window, promotion approval history or rollback controls.

**Fix:** add current champion health, data freshness, label delay, drift severity, artifact hash, promotion audit history, rollback action and an explicit “no data/no champion” state.

## Claims that should be tightened

- “Production-ready” should be replaced with “research prototype” or backed by deployment, security and reliability evidence.
- “Drift-triggered automated retraining” is accurate for the benchmark pipeline, but the API does not itself run retraining or receive a live stream.
- “Industry convention” for PSI thresholds should be presented as a heuristic, not a universal rule.
- The experiment is strong evidence on ELEC2, not evidence that the strategy transfers to arbitrary production datasets.
- The README and interview notes should be generated from the current `experiment_summary.json` so numbers cannot drift. The checked-in interview notes currently use older rounded results than the latest local run.

## MAANG-style interview questions to prepare for

1. Why is PSI needed in addition to KS, and how did you calibrate 0.10?
2. Why is the promotion test one batch rather than a confidence-bounded multi-window test?
3. What happens when labels arrive three days late?
4. How do you prevent a moving reference from absorbing a slow attack or gradual degradation?
5. What happens if two workers promote models at the same time?
6. How do you roll back a bad model and prove which artifact served a prediction?
7. How does a clean deployment obtain its first champion?
8. What is your alerting strategy when drift is detected but performance has not yet degraded?
9. How would you support categorical, missing, sparse and high-cardinality features?
10. What is the cost of false positives versus false negatives for retraining?
11. How would you test the system on recurring, seasonal and gradual drift?
12. Which part is actually online, and which part is an offline benchmark?

## Highest-value upgrade plan

### Phase 1 — make the repo reliably runnable

1. Fix `/tmp` test paths with `tmp_path`.
2. Add a pinned lock file and supported Python matrix.
3. Add a one-command local bootstrap that downloads or loads a fixture, trains a champion and starts API/dashboard.
4. Add a Docker compose smoke test that checks `/health`, `/readyz` and `/predict`.
5. Add an artifact manifest with hash and feature schema.

### Phase 2 — make the decision defensible

1. Add delayed labels and prediction/outcome joins.
2. Replace the one-batch promotion margin with confidence intervals and repeated windows.
3. Calibrate thresholds and quantify false-positive/false-negative rates.
4. Add a fixed baseline alongside the moving reference.
5. Add calibration, PR-AUC, class-specific recall and cost-weighted metrics.

### Phase 3 — make it production-shaped

1. Add auth, structured logs, metrics, tracing, readiness checks and rate limits.
2. Add migrations, secrets, backups, rollback and concurrency tests.
3. Add shadow deployment and canary promotion.
4. Add model/data contracts and schema evolution.
5. Add a real alert route with ownership and runbook links.

## Hiring recommendation

**Shortlist for an entry-level ML platform or applied ML interview.** The experiment design, temporal validation, baseline comparison and honest limitations are meaningful differentiators. For a production ML engineer role, do not present the repository as complete. Present it as a measured benchmark plus a prototype of the monitoring loop, and be ready to explain the deployment and label-latency gaps.

Suggested one-line description:

> Built and evaluated a concept-drift monitoring prototype on the chronological ELEC2 benchmark, combining KS/PSI detection, delayed-safe temporal validation, gated champion-challenger promotion and SQL-backed model lineage; retraining improved minority-class F1 by about 28% over a frozen baseline while accuracy moved about 1%.
