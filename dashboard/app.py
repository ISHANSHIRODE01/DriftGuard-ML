"""Beginner-friendly overview of the ELEC2 benchmark and live predictions."""
import hashlib
import time
import json
import os
import sys
from pathlib import Path

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


st.set_page_config(page_title="DriftGuard | Model overview", page_icon=":material/monitoring:", layout="wide")
from dashboard.playground import header, playground, record_outcome

dark, section = header()
if section == "Compare CSVs":
    from dashboard.workspace import workspace
    workspace(dark)
    st.stop()


def percent(value):
    return "—" if pd.isna(value) else f"{value:.1%}"


def metric(column, name, value, note):
    with column.container(border=True, height="stretch"):
        st.metric(name, value)
        st.caption(note)


def chart(frame, field, label, color, bars=False):
    values = dict(x=frame.batch_index, y=frame[field], name=label,
                  hovertemplate="Batch %{x} · %{y:.1%}<extra></extra>")
    if bars:
        trace = go.Bar(**values, marker_color=color)
    else:
        trace = go.Scatter(**values, mode="lines+markers", line=dict(color=color, width=3),
                           marker_size=5, fill="tozeroy",
                           fillcolor=f"rgba{(*bytes.fromhex(color[1:]), 0.11)}")
    fig = go.Figure(trace)
    fig.update_layout(font_color="#bac7df" if dark else "#41516a", template="plotly_dark" if dark else "plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=320, margin=dict(l=0,r=12,t=12,b=0), hovermode="closest",
                      dragmode=False, bargap=.32)
    if not bars:
        fig.add_hline(y=frame[field].mean(), line_dash="dot", line_color=color,
                      line_width=1.5, annotation_text="Average", annotation_position="top left",
                      annotation_bgcolor="#152134" if dark else "#ffffff")
    fig.update_yaxes(range=[0,1.04], tickformat=".0%", dtick=.25, gridcolor="rgba(130,145,163,.2)")
    fig.update_xaxes(title="Batch number", nticks=7, showgrid=False)
    st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar":False, "scrollZoom":False})


def monitoring(url, headers):
    if not headers["X-API-Key"]:
        return None, "DG_API_KEY is missing."
    try:
        with httpx.Client(base_url=url, headers=headers, timeout=6) as client:
            def fetch(path):
                return client.get(path).raise_for_status().json()

            snapshot = client.get("/monitoring/snapshot")
            if snapshot.status_code != 404:
                return snapshot.raise_for_status().json(), None
            state = fetch("/operations")
            if not {"alerts", "fixed_share", "sha256", "pending", "oldest_pending",
                    "latest_label", "outcomes", "history"}.issubset(state):
                return None, "Unexpected monitoring response. Check DG_API_URL."
            return dict(state=state, timeline=fetch("/monitoring/timeline")["timeline"],
                        models=fetch("/models")["models"],
                        features=fetch("/monitoring/features")["features"]), None
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code in (401,403):
            return None, "The API rejected DG_API_KEY."
        return None, f"Monitoring returned HTTP {code}. Check the API service."
    except httpx.TimeoutException:
        return None, "The API timed out. Retry when the service is ready."
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, KeyError, TypeError):
        return None, "Check DG_API_URL and whether the API is running."


api = os.getenv("DG_API_URL", "").strip().rstrip("/")
headers = {"X-API-Key": os.getenv("DG_API_KEY", "")}
def clear_monitoring():
    st.session_state.pop("monitoring_result", None)


identity = (api, hashlib.sha256(headers["X-API-Key"].encode()).digest())
cached = st.session_state.get("monitoring_result")
if cached and cached[0] == identity and time.monotonic() < cached[1]:
    bundle, reason = cached[2]
else:
    bundle, reason = monitoring(api, headers) if api else (None, "DG_API_URL is missing.")
    st.session_state.monitoring_result = (identity, time.monotonic() + (20 if bundle else 5), (bundle, reason))
demo = bundle is None
if demo:
    bundle = json.loads(Path(__file__).with_name("benchmark.json").read_text(encoding="utf8"))
    state = {"fixed_share": bundle["fixed_share"]}
    st.html('<div class="demo-note"><b>Demo mode</b> &nbsp; Using a saved model and historical data. Live monitoring is offline.</div>')
else:
    state = bundle["state"]
timeline = pd.DataFrame(bundle["timeline"])
models = pd.DataFrame(bundle["models"])
features = pd.DataFrame(bundle["features"])

guidance = {
    "Missing or invalid champion": "**Model verification failed.** Check the model file in Models before relying on predictions.",
    "Sustained drift against the initial reference": "**Test data has shifted.** Compare accuracy in History with the input trends in Drift.",
    "Labels overdue by more than 24 hours": "**Some results are over a day late.** Check the outcome feed in Live before judging prediction quality.",
}
try_it, overview, drift, live, registry = st.tabs(["Predict", "History", "Drift", "Live", "Models"])
with try_it:
    playground(None if demo else api, headers, dark)

def alerts():
    if demo:
        return
    for alert in state["alerts"]:
        st.warning(guidance.get(alert, alert), icon=":material/warning:")
    if not state["alerts"]:
        st.success("No active monitoring alerts.", icon=":material/check_circle:")


active = models[models.is_champion] if not models.empty else models
version = f"v{int(active.version.iloc[0])}" if not active.empty else "None"

with overview:
    alerts()
    if timeline.empty:
        st.info("No test batches yet. Run the benchmark to see accuracy and data changes here.")
    else:
        last = timeline.iloc[-1]
        st.subheader("Latest test results")
        st.caption(f"Historical electricity data (ELEC2) · Batch {int(last.batch_index)} · A batch is a group of predictions checked together.")
        a,b,c = st.columns(3)
        delta = timeline.batch_accuracy.diff().iloc[-1] * 100
        change = "Share of correct predictions" if pd.isna(delta) else f"{delta:+.1f} percentage points since the last batch"
        metric(a, "Correct predictions", percent(last.batch_accuracy), change)
        metric(b, "Inputs that changed", percent(last.drift_share),
               f"{int(last.n_features_drifted)} inputs shifted from the training data")
        metric(c, "Benchmark model" if demo else "Current model", version,
               "Saved demo version" if demo else ("Model file verified" if state["sha256"] else "Verification needed"))
        accuracy_panel, f1_panel = st.columns(2, gap="medium")
        with accuracy_panel.container(border=True, height="stretch", key="accuracy_chart"):
            st.subheader("Accuracy over time")
            st.caption("The share of correct predictions in each test batch.")
            chart(timeline, "batch_accuracy", "Accuracy", "#52dfc7" if dark else "#00796c")
            st.write(f"Across **{len(timeline)} batches**, average accuracy was **{percent(timeline.batch_accuracy.mean())}**.")
        with f1_panel.container(border=True, height="stretch", key="f1_chart"):
            st.subheader("Identifying above-average prices")
            st.caption("F1 balances precision and recall for the above-average class.")
            chart(timeline, "batch_f1", "F1", "#a99aff" if dark else "#6551d5")
            st.write(f"Across **{len(timeline)} batches**, average F1 was **{percent(timeline.batch_f1.mean())}**.")

with drift:
    st.subheader("What changed in the data?")
    st.write("Drift means the pattern of incoming values has shifted. For example, electricity demand may be higher than usual. A change alone doesn’t tell us whether predictions got worse.")
    if timeline.empty:
        st.info("No data comparisons yet.")
    else:
        a,b = st.columns(2)
        metric(a, "Compared with original training data", percent(state["fixed_share"]), "Share of inputs that changed in the latest batch")
        metric(b, "Compared with recent training data", percent(last.drift_share), "Uses the model that scored the latest batch")
        counts, trend = st.columns([1,1.2], gap="medium")
        if not features.empty:
            with counts.container(border=True, height="stretch", key="counts"):
                st.subheader("Which inputs changed most often?")
                st.caption("Share of monitored batches where each input changed compared with its training data.")
                names = {"nswprice":"New South Wales price","nswdemand":"New South Wales demand",
                         "vicprice":"Victoria price","vicdemand":"Victoria demand","transfer":"Electricity transfer"}
                for row in features.sort_values("drift_rate", ascending=False).itertuples():
                    st.progress(float(row.drift_rate), text=f"{names.get(row.feature,row.feature)} · {row.times_drifted} of {row.n} batches ({row.drift_rate:.0%})")
        with trend.container(border=True, height="stretch", key="trend"):
            st.subheader("Share of inputs that changed over time")
            chart(timeline, "drift_share", "Changed inputs", "#ffbf69" if dark else "#b65c09", bars=True)
        with st.expander("Technical details"):
            st.write("For numerical inputs, the detector checks both statistical significance (KS) and the size of the shift (PSI).")
            st.dataframe(features, hide_index=True)

with live:
    if demo:
        st.subheader("Live monitoring is offline")
        st.write(reason)
        st.caption("The dashboard needs a running DriftGuard API, its base URL and a matching API key. Demo predictions stay separate.")
        st.button("Retry connection", on_click=clear_monitoring)
    else:
        alerts()
        st.button("Refresh results", on_click=clear_monitoring)
        record_outcome(api, headers)
        st.subheader("Live prediction results")
        st.write("Each prediction needs an actual outcome before we can score it. These results are separate from the historical test batches.")
        a,b = st.columns(2)
        metric(a, "Waiting for outcomes", state["pending"], "Oldest request · " + str(state["oldest_pending"] or "None"))
        metric(b, "Outcomes received", sum(r["count"] for r in state["outcomes"]), "Last received · " + str(state["latest_label"] or "None"))
        st.caption("All times are UTC.")
        if state["outcomes"]:
            outcomes = pd.DataFrame(state["outcomes"])
            outcomes["accuracy"] = outcomes.accuracy.map(percent)
            st.dataframe(outcomes.rename(columns={"version":"Model version","count":"Scored predictions","accuracy":"Accuracy"}), hide_index=True)
        else:
            st.info("No outcomes received yet. Accuracy will appear here once results arrive.")

with registry:
    st.subheader("Model history")
    label = "Saved model" if demo else "Current model"
    st.write(f"{label} **{version}** · {len(models)} versions trained")
    if not models.empty:
        table = models[["version","algorithm","val_accuracy","val_f1","is_champion"]].copy()
        for col in ["val_accuracy","val_f1"]:
            table[col] = table[col].map(percent)
        table.columns = ["Version","Algorithm","Validation accuracy","Validation F1","Current"]
        st.dataframe(table.iloc[::-1], hide_index=True)
    with st.expander("How are models chosen?"):
        st.write("The benchmark can train a replacement when at least half the inputs shift or accuracy falls more than five percentage points below validation accuracy. A waiting period limits repeated training.")
        st.write("A replacement must avoid losing accuracy in either of two test batches and show a positive lower confidence bound for its accuracy gain.")
        if not timeline.empty:
            st.write(f"Training started {int(timeline.retrain_triggered.sum())} times.")
            events = timeline[timeline.retrain_triggered | timeline.trigger_reason.str.contains('bound', na=False)]
            st.dataframe(events[['batch_index','n_features_drifted','batch_accuracy','trigger_reason']], hide_index=True)
    if not demo:
        with st.expander("Model file verification and change log"):
            st.write("Verified file fingerprint (SHA-256)")
            st.code(state["sha256"] or "Unavailable")
            st.dataframe(state["history"], hide_index=True)
        if os.getenv("DG_STREAMLIT_WRITES") == "1":
            with st.expander("Admin · Restore a previous model"):
                st.warning("Restoring a version changes the model used for future predictions.")
                with st.form("rollback", clear_on_submit=True):
                    target = st.number_input("Previously active version", min_value=1, step=1)
                    reason = st.text_input("Reason")
                    secret = st.text_input("Operator key", type="password")
                    if st.form_submit_button("Restore model"):
                        try:
                            httpx.post(api + "/rollback", headers={**headers, "X-Admin-Key": secret},
                                       json={"version":target,"reason":reason}).raise_for_status()
                            clear_monitoring()
                            st.rerun()
                        except httpx.HTTPError:
                            st.error("Restore failed. Check the operator key, reason, version and model file.")
