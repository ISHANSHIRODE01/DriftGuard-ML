# DriftGuard web console

## Personal accounts

Open http://127.0.0.1:3000 after launching the demo. Choose Create account and use a unique password of at least 12 characters. The local launcher persists accounts in .local/accounts.db. Without SMTP, local email addresses are unverified. Keep the demo on loopback.

Save privately stores prediction inputs and results or report summaries including category values. Raw CSVs are excluded. My workspace allows viewing, downloading and deleting saved items (100 per account, 512 KiB each). Deleting the account removes its library and grants. Shared operational observations remain separate.

For hosting use Node 24.15 or newer in the 24 series. Set BETTER_AUTH_URL to the HTTPS origin of the Next.js service, BETTER_AUTH_SECRET to a persistent random secret of at least 32 bytes, and DG_AUTH_DATABASE_URL to a PostgreSQL connection string. Prefer a dedicated identity database. Back it up before upgrading. Schema initialization runs on first use.

Use a Google OAuth web client. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET privately on the web service. Register http://127.0.0.1:3000/api/auth/callback/google locally. For hosting append /api/auth/callback/google to the HTTPS origin. See [Google setup](https://better-auth.com/docs/authentication/google). Set SMTP_URL and MAIL_FROM for hosted email registration, verification and password reset. Configure at least one provider before hosting.

New accounts get personal benchmark access only. For live access an administrator must independently confirm identity and grant viewer or operator in dg_grants using the immutable account ID shown under Account and security. Removing the grant restores personal access. DG_MODE=demo ignores live grants.

Run node tests/accounts.mjs from frontend against the demo and python -m scripts.check tests/browser_live.py from the repository root for the isolated role and Google redirect checks.

Next.js hosts accounts and saved work. FastAPI handles scoring and monitoring.

## Local demo

Use Node 24, Chrome for browser tests and the repository's Python environment. From the repository root run

```sh
npm --prefix frontend ci
npm --prefix frontend run build
python -m scripts.console_demo
```

Open http://127.0.0.1:3000. The launcher starts a loopback API on 8012 with a temporary key. It uses the saved ELEC2 benchmark and forest, with no write controls. The price classifier compares the current interval to the previous 24-hour average. It does not serve the separate forecasting experiments.

## Live mode

Use the five secrets listed in README and run docker compose up --build web. Keep Streamlit private.

Build from frontend with npm ci and npm run build. Start with npm start. Set DG_API_URL and DG_API_KEY server-side. DG_MODE=demo forces benchmark access.

Operators may save and label live observations. Admin rollback stays in the separate API.

## CSV workflow

Compare CSVs accepts UTF-8 files up to 2 MB each, 60 columns, 20,000 rows and 200,000 cells. Use non-sensitive files. Up to five projects live in browser memory. Reloading clears them. Both files travel to the API on inspection and comparison, without registry writes. Replacing the incoming file or changing selected inputs clears the report. Export HTML or JSON first.

## Verification

Run `npm --prefix frontend run typecheck` and `python -m scripts.check`. While the demo is running use `npm --prefix frontend test`. For a live browser test after building, run `python -m scripts.check tests/browser_live.py` with ports 3019 and 8019 free. This uses a fresh SQLite fixture and test models. It never writes to a deployed registry.

## Phase 4 monitoring and Render rollout

The authenticated GET /monitoring/snapshot endpoint combines operational state, model metadata, feature counts and up to 120 recent batches. GET /monitoring/timeline retains the full history. Each FastAPI process starts one refresh thread. It begins collecting after the first snapshot read, refreshes every DG_MONITOR_SECONDS (default 30, minimum 5) and pauses after three minutes without a reader. This is a dashboard refresh job, not a durable training scheduler. Writes invalidate the local process snapshot. Other replicas can lag until their next refresh.

Next checks every 30 seconds while visible. The captured timestamp shows snapshot age. Failed refreshes keep the previous view with a warning. The Streamlit client reuses successful results for 20 seconds per session and supports the previous API when the new endpoint returns 404. Retry, Refresh results, saves and outcome submissions clear its local cache.

Deploy the updated API before Next.js and verify web /healthz, then /api/snapshot in a viewer session.

With the local demo running, execute node tests/performance.mjs from frontend. The check holds a monitoring request open while switching tabs. It reports time to the first chart and two browser frame callbacks per switch. These local timings do not measure Render startup or network latency.
