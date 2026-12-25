# DriftGuard | Client acceptance review

24 December 2026 · Local release candidate · **Production approval withheld**

The candidate is suitable for a supervised evaluation with synthetic or approved non-sensitive data. It is not approved to process confidential client data or make trading decisions. The public Render service was last observed serving Streamlit. This review did not change Render or GitHub.

## What the client receives

- A Next.js console, FastAPI service, Streamlit compatibility dashboard, model registry, database migrations, benchmark and automated checks.
- A saved ELEC2 example and isolated CSV comparisons. Files are processed by the server. Up to five projects remain in the active browser tab and disappear on reload. Download the HTML or JSON report before replacing data or closing the tab.
- A classifier for the current NSW electricity price relative to the previous day. The separate [forecasting study](FORECASTING.md) evaluates future intervals. No forecast accuracy or client-data performance is guaranteed.
- Live observations and delayed labels feed monitoring. Training and promotion run in the benchmark pipeline. Background monitoring refreshes summaries, not models. Alerts are shown in the UI and logs. No outbound alert delivery, persistent client workspaces or human approval queue is included.

## Acceptance evidence

Run `python -m scripts.check` from the project root. The launcher uses a fresh workspace under .local so Windows does not need access to the global pytest temporary directory.

| Check | Local result | Scope |
| --- | --- | --- |
| Python | 82 passed, five deprecation warnings | 92% statement coverage over src and dashboard. Excludes scripts and frontend. |
| Live integration | Passed separately | Temporary SQLite registry and signed test models. Anonymous requests rejected, viewer read access, operator prediction and delayed label verified. |
| Recovery | Passed | Restored SQLite backup and signed files, matched prediction probability and finished a pending outcome. Damaged artifacts fail readiness. Migration round trip and rollback tested. |
| Web | Passed | Next production build, strict TypeScript, prediction, sample and uploaded CSVs, project switching, HTML and JSON downloads. Chrome at 375, 768 and 1440 pixels. |
| Accessibility | No automated violations in 12 views | axe WCAG 2.0/2.1 A and AA checks for six initial screens in two themes. Screen readers, keyboard journeys and other browsers still need manual review. |
| Responsiveness | First chart at 949 ms desktop and 952 ms narrow viewport | One local Chrome run per viewport. Navigation took 18–31 ms to two animation frames with a snapshot held open. These are not service-level guarantees. |
| Dependencies | npm audit reported zero known issues. pip check passed. | pip-audit reported one open advisory across 113 local Python distributions after upgrading pip. The Linux image needs its own scan. |
| Deployment | Outstanding | Compose and workflow YAML parsed. Docker, PostgreSQL staging, GitHub Actions and the new release on Render have not been verified. |

## Decisions required before production

| Priority | Owner | Required evidence |
| --- | --- | --- |
| Blocker | Platform owner | Verify database retention and backups. The supplied Render notice listed 20 January 2027 as the expiry date. Check current plan and retain a tested independent backup before cutover. |
| Blocker | Security owner | Replace previously shared API and admin secrets. Update consumers together. Plan signing-key rotation with verified archives and a controlled re-signing procedure. Changing the key alone invalidates existing model manifests. Keep original recovery material secured until restore is proven. |
| Blocker | Security owner | Resolve Pillow 13.0.0 advisory CVE-2026-137940 or record a reviewed, time-limited risk decision. The local audit supplied no fixed version. Verify the deployed lock and image again. |
| Blocker | Platform and QA | Build on Linux, run PostgreSQL bootstrap, restore to a separate staging database, verify the signed model, web login and smoke checks, then rehearse application rollback. Do not deploy the old root render.yaml as a complete stack. |
| High | Client administrator | Verify identities before granting live access. Configure HTTPS, an identity provider and network restrictions. |
| High | Product owner | Agree on target load, availability, latency, backup frequency and restore objectives. Test cold and warm loads on the actual plan. Record p50/p95 and errors for concurrent viewers before promising an SLA. |
| High | ML owner | Define the intended target, validate on representative time-ordered client data and agree on promotion and drift thresholds. Review rights to redistribute the benchmark and model. |

## Access and data handling

Follow [personal account setup](WEB.md) for the current release. The RC1 review predates personal accounts.

Keep FastAPI internal. Use HTTPS at the user-facing boundary, block direct access around the gateway and configure request throttling there. DG_RATE is shared by authenticated requests per API process. Streamlit has no built-in user login. Keep it private. Writes default off. DG_STREAMLIT_WRITES=1 is reserved for trusted local use. Never include credentials, uploaded data, databases, local logs or raw client exports in a handover.

## Deployment, verification and rollback

1. Record the source archive checksum, current application revision, champion version and manifest fingerprint, active configuration names and the backup reference. Assign an on-call owner. Verify the backup on an isolated system.
2. Start with the saved demo. Run the live integration test against disposable data. Use a staging database for Compose. The smoke command creates an observation.
3. Deploy the API before the web service. Verify API /livez and /readyz and web /healthz. The web health route checks the process only. Confirm the authenticated snapshot has the expected champion and recent timestamp. Confirm an unauthenticated browser receives 401.
4. In staging, preview an input, record one test observation, label it and verify the pending count returns to baseline. Compare two non-sensitive CSVs and inspect both reports. Verify a viewer cannot save. Check that metrics and API request IDs are available.
5. Shift traffic only after the release owner signs off. If readiness, integrity, response shape or agreed performance fails, stop writes and route back to the previous compatible application revision. Preserve logs and request IDs. Recheck readiness and one preview.
6. For a model-only regression, use the authenticated rollback procedure in README with a previously promoted verified version and a meaningful reason. Recheck the champion, fingerprint and prediction. Do not downgrade the schema as routine rollback. Restore a database backup to a separate instance and reconcile later writes before switching.

## Operating checks

- **Stale data** — Check the displayed capture time, API readiness, database connectivity and background refresh logs. A cached result may remain visible after a failed request.
- **Model verification failure** — Stop serving predictions. Check the artifact path, matching signing material and runtime version. Restore from a verified backup. Never bypass verification.
- **Missing labels** — Investigate the outcome feed and oldest pending timestamp. A label older than 24 hours triggers a dashboard warning. Reposting an identical label is safe. A conflicting label returns 409.
- **Slow UI** — Separate HTML response time from chart rendering and API timing. The prior Streamlit deployment returned initial HTML after 22.5 seconds in one observation. Test the new Next service independently.

Record evidence links, residual risk decisions, approver names and acceptance date in the client's release system. No client approval has been recorded here.
