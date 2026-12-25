"use client";
import { useState, useEffect, useRef, useCallback } from "react";
import {
  LayoutDashboard,
  SlidersHorizontal,
  Files,
  Layers,
  Activity,
  RefreshCw,
  ChartNoAxesCombined,
  ArrowUpRight,
  TriangleAlert,
  CheckCircle2,
  Radio,
} from "lucide-react";
import { Button } from "../components/ui/button";
import dynamic from "next/dynamic";

import Predict from "./predict";
import Workspace from "./workspace";
const Chart = dynamic(() => import("./chart"), { ssr: false });
const nav = ["Overview", "Predict", "Compare CSVs", "Drift", "Models", "Live"];
const icons = [
  LayoutDashboard,
  SlidersHorizontal,
  Files,
  ChartNoAxesCombined,
  Layers,
  Radio,
];
const titles = [
  "Model overview",
  "Electricity price prediction",
  "Compare datasets",
  "Input drift",
  "Model registry",
  "Live monitoring",
];
const intro = [
  "Track performance and changes in electricity market data.",
  "Estimate whether the current NSW price is above its previous 24-hour average.",
  "Find what changed between two CSV files.",
  "See which inputs changed and how often.",
  "Compare validation performance across trained versions.",
  "Check alerts, delayed labels and model integrity.",
];
type Batch = {
  batch_index: number;
  batch_accuracy: number;
  batch_f1: number;
  drift_share: number;
  trigger_reason: string;
};
type Snapshot = {
  demo: boolean;
  canWrite?: boolean;
  timeline: Batch[];
  fixed_share: number;
  features: { feature: string; n: number; times_drifted: number }[];
  models: {
    version: number;
    algorithm: string;
    is_champion: boolean;
    val_accuracy: number;
    val_f1: number;
    mlflow_run_id?: string;
  }[];
  state?: {
    alerts: string[];
    sha256: string;
    pending: number;
    latest_label: string;
    oldest_pending: string;
    outcomes: { version: number; count: number; accuracy: number }[];
    history: { created: string; version: number; reason: string }[];
  };
};
const pct = (x: number) =>
  x == null ? "Unavailable" : (100 * x).toFixed(1) + "%";
import Profile, { type Person } from "./profile";
export default function Home({ person }: { person: Person | null }) {
  const [dark, D] = useState(false),
    [tab, T] = useState(0),
    [data, S] = useState<Snapshot>(),
    [error, E] = useState(""),
    [busy, B] = useState(false),
    [time, H] = useState("");
  const current = useRef<AbortController | null>(null);
  const refresh = useCallback(async (background = false) => {
    if (background && (document.hidden || current.current)) return;
    current.current?.abort();
    const controller = new AbortController();
    current.current = controller;
    if (!background) B(true);
    try {
      const response = await fetch("/api/snapshot", {
        cache: "no-store",
        signal: controller.signal,
      });
      if (response.status === 401) {
        location.replace("/");
        return;
      }
      const r = await response.json();
      if (controller.signal.aborted) return;
      if (r.error) E(r.error);
      else {
        E("");
        S(r.data as Snapshot);
        H(new Date(r.data.captured_at ?? Date.now()).toLocaleTimeString());
      }
    } catch {
      if (!controller.signal.aborted)
        E("Unable to reach the dashboard server.");
    } finally {
      if (current.current === controller) {
        current.current = null;
        B(false);
      }
    }
  }, []);
  useEffect(() => {
    D(localStorage.theme === "dark");
    const sync = (event: StorageEvent) => {
      if (event.key === "dg-account") location.replace("/");
    };
    window.addEventListener("storage", sync);
    const page = (event: PageTransitionEvent) => {
      if (event.persisted) location.reload();
    };
    window.addEventListener("pageshow", page);
    refresh();
    return () => {
      current.current?.abort();
      window.removeEventListener("storage", sync);
      window.removeEventListener("pageshow", page);
    };
  }, [refresh]);
  useEffect(() => {
    if (data?.demo) return;
    const timer = setInterval(() => refresh(true), 30000);
    return () => clearInterval(timer);
  }, [data?.demo, refresh]);
  const rows = data?.timeline || [],
    last = rows.at(-1),
    model = data?.models.find((m) => m.is_champion),
    state = data?.state;
  const labels = rows.map((r) => String(r.batch_index));
  function features() {
    return (
      <article>
        <h2>Most frequent changes</h2>
        <p>Batches with drift per input</p>
        {data?.features.map((f) => (
          <div key={f.feature} className="my-5">
            <div className="flex justify-between text-sm mb-2">
              <b>{f.feature}</b>
              <span>
                {f.times_drifted} / {f.n}
              </span>
            </div>
            <meter min={0} max={f.n} value={f.times_drifted} />
          </div>
        ))}
        {!data?.features.length && <p>No feature checks yet.</p>}
      </article>
    );
  }
  return (
    <div className="shell" data-dark={dark}>
      <aside>
        <strong className="brand">
          <i>
            <Activity size={23} />
          </i>
          DriftGuard
        </strong>
        <nav>
          {nav.map((n, i) => {
            const Icon = icons[i];
            return (
              <button
                key={n}
                aria-current={tab === i ? "page" : undefined}
                onClick={() => T(i)}
              >
                <Icon size={18} />
                {n}
              </button>
            );
          })}
        </nav>
        {person ? (
          <Profile person={person} />
        ) : (
          <a className="account-link" href="/">
            Sign in
          </a>
        )}
      </aside>
      <main>
        <header>
          <b className="crumb">Workspace &nbsp; / &nbsp; {nav[tab]}</b>
          <span className="badge" data-error={!!error}>
            {busy
              ? "Refreshing"
              : error
                ? "Disconnected"
                : data?.demo
                  ? "Saved demo"
                  : data
                    ? "API connected"
                    : "Connecting"}
          </span>
          <button
            aria-label="Refresh monitoring"
            disabled={busy}
            onClick={() => refresh()}
          >
            <RefreshCw className={busy ? "animate-spin" : ""} size={17} />
          </button>
          <div className="switch">
            {["Light", "Dark"].map((m, i) => (
              <button
                key={m}
                aria-pressed={dark === !!i}
                onClick={() => {
                  D(!!i);
                  localStorage.theme = m.toLowerCase();
                }}
              >
                {m}
              </button>
            ))}
          </div>
        </header>
        <section>
          <div className="heading">
            <div>
              <h1>{titles[tab]}</h1>
              <p>{intro[tab]}</p>
            </div>
            {tab === 0 && (
              <Button onClick={() => T(1)}>
                Try prediction <ArrowUpRight size={17} />
              </Button>
            )}
          </div>
          {error && (
            <p role="alert">
              {error} {data && "Showing the last successful refresh."}
            </p>
          )}
          <div hidden={tab !== 2}>
            <Workspace owner={person?.id} dark={dark} />
          </div>
          {!data && tab !== 2 && !error && (
            <article aria-live="polite">Loading monitoring data...</article>
          )}
          {data && (
            <>
              <div hidden={tab !== 1}>
                <Predict
                  owner={person?.id}
                  canWrite={!!data.canWrite}
                  demo={data.demo}
                  refresh={refresh}
                />
              </div>
              {(tab === 0 || tab === 3) && (
                <>
                  <div className="meta">
                    {data.demo ? "Historical benchmark" : "API snapshot"}{" "}
                    {last && " / Batch " + last.batch_index} &nbsp; · &nbsp;
                    {data.demo ? "Retrieved" : "Captured"} {time}
                  </div>
                  {state?.alerts.map((a) => (
                    <p role="alert" key={a}>
                      {a}
                    </p>
                  ))}
                  {last ? (
                    <>
                      <div className="metrics">
                        <article>
                          <CheckCircle2 />
                          <p>Accuracy</p>
                          <strong>{pct(last.batch_accuracy)}</strong>
                          <p>Correct predictions</p>
                        </article>
                        <article>
                          <TriangleAlert />
                          <p>Input drift</p>
                          <strong>{pct(last.drift_share)}</strong>
                          <p>Changed vs recent reference</p>
                        </article>
                        <article>
                          <Layers />
                          <p>
                            {tab === 3 ? "Original reference" : "Current model"}
                          </p>
                          <strong>
                            {tab === 3
                              ? pct(data.fixed_share)
                              : model
                                ? "v" + model.version
                                : "None"}
                          </strong>
                          <p>
                            {tab === 3
                              ? "Share of inputs changed"
                              : model?.algorithm}
                          </p>
                        </article>
                      </div>
                      <div className="grid2">
                        <article>
                          <h2>
                            {tab === 0
                              ? "Performance over time"
                              : "Drift over time"}
                          </h2>
                          <p>
                            {tab === 0
                              ? "Accuracy and F1 score"
                              : "Share of changed inputs"}{" "}
                            across {rows.length} batches
                          </p>
                          <Chart
                            dark={dark}
                            labels={labels}
                            series={
                              tab === 0
                                ? {
                                    Accuracy: rows.map((r) => r.batch_accuracy),
                                    F1: rows.map((r) => r.batch_f1),
                                  }
                                : {
                                    "Changed inputs": rows.map(
                                      (r) => r.drift_share,
                                    ),
                                  }
                            }
                          />
                        </article>
                        {features()}
                      </div>
                      <article>
                        <h2>Batch history</h2>
                        <table>
                          <thead>
                            <tr>
                              <th>Batch</th>
                              <th>Accuracy</th>
                              <th>F1</th>
                              <th>Drift</th>
                              <th>Retraining decision</th>
                            </tr>
                          </thead>
                          <tbody>
                            {rows
                              .slice()
                              .reverse()
                              .map((r) => (
                                <tr key={r.batch_index}>
                                  <td>{r.batch_index}</td>
                                  <td>{pct(r.batch_accuracy)}</td>
                                  <td>{pct(r.batch_f1)}</td>
                                  <td>{pct(r.drift_share)}</td>
                                  <td>{r.trigger_reason || "—"}</td>
                                </tr>
                              ))}
                          </tbody>
                        </table>
                      </article>
                    </>
                  ) : (
                    <article>No batches recorded yet.</article>
                  )}
                </>
              )}
              {tab === 4 && (
                <article>
                  <h2>{data.models.length} trained versions</h2>
                  <table>
                    <thead>
                      <tr>
                        <th>Version</th>
                        <th>Algorithm</th>
                        <th>Accuracy</th>
                        <th>F1</th>
                        <th>MLflow run</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.models
                        .slice()
                        .reverse()
                        .map((m) => (
                          <tr key={m.version}>
                            <td>
                              v{m.version}{" "}
                              {m.is_champion && (
                                <span className="badge">Champion</span>
                              )}
                            </td>
                            <td>{m.algorithm}</td>
                            <td>{pct(m.val_accuracy)}</td>
                            <td>{pct(m.val_f1)}</td>
                            <td>{m.mlflow_run_id || "—"}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </article>
              )}
              {tab === 5 &&
                (state ? (
                  <>
                    <article>
                      <h2>
                        {state.alerts.length
                          ? "Monitoring alerts"
                          : "No active alerts"}
                      </h2>
                      {state.alerts.map((a) => (
                        <p role="alert" key={a}>
                          {a}
                        </p>
                      ))}
                      <p>
                        Awaiting labels · {state.pending} &nbsp; Oldest ·{" "}
                        {state.oldest_pending || "—"}
                      </p>
                      <p>Latest outcome · {state.latest_label || "None"}</p>
                      <p className="break-all">
                        Verified SHA-256 ·{" "}
                        {state.sha256 || "Verification unavailable"}
                      </p>
                    </article>
                    <article>
                      <h2>Scored outcomes</h2>
                      {state.outcomes.map((o) => (
                        <p key={o.version}>
                          v{o.version} · {o.count} results · {pct(o.accuracy)}{" "}
                          accuracy
                        </p>
                      ))}
                      {!state.outcomes.length && <p>No labels received.</p>}
                    </article>
                    <article>
                      <h2>Model decisions</h2>
                      {state.history.map((h, i) => (
                        <p key={i}>
                          {h.created} · v{h.version} · {h.reason}
                        </p>
                      ))}
                    </article>
                  </>
                ) : (
                  <article>
                    Live monitoring is unavailable in saved demo mode.
                  </article>
                ))}
            </>
          )}
        </section>
      </main>
    </div>
  );
}
