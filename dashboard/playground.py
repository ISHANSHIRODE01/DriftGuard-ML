"""Interactive ELEC2 scenarios. Previews never create pending observations."""
import os
from pathlib import Path

from dashboard.demo import preview

import httpx
import streamlit as st

FIELDS = ("nswprice", "nswdemand", "vicprice", "vicdemand", "transfer", "period", "day")
SAMPLES = {
    "Morning": (.077759, .541208, .005114, .566028, .532895, .340426, 3),
    "Midday": (.047286, .360607, .003467, .422915, .414912, .510638, 6),
    "Midnight": (.028011, .350491, .000841, .357846, .661404, 0., 4),
}


def header():
    with st.container(horizontal=True, vertical_alignment="center", key="topbar"):
        st.html('<div class="brand"><span class="mark"></span>DriftGuard</div>', width="content")
        section = st.segmented_control("Workspace", ["Electricity demo", "Compare CSVs"],
                                       default="Electricity demo", label_visibility="collapsed",
                                       required=True, key="workspace_choice")
        choice = st.segmented_control("Theme", ["Light", "Dark"], default="Light",
                                      selection_mode="single", label_visibility="collapsed",
                                      required=True, key="theme_choice")
    if choice:
        st.session_state.palette = choice
    dark = st.session_state.get("palette") == "Dark"
    css = Path(__file__).with_name("style.css").read_text(encoding="utf-8-sig")
    mode = "dark" if dark else "light"
    # Streamlit paints dataframe cells on a canvas using the browser's native app theme.
    native = st.context.theme.type or "light"
    canvas = "none" if native == mode else "invert(1) hue-rotate(180deg) contrast(.84)"
    st.html("<style>" + css.replace("MODE", mode).replace("FRAME_FILTER", canvas) + "</style>")
    if section:
        st.session_state.current_workspace = section
    return dark, st.session_state.get("current_workspace", "Electricity demo")


def load_sample(name):
    st.session_state.update(dict(zip(FIELDS, SAMPLES[name])))
    st.session_state.sample = name


def playground(api, headers, dark):
    if "nswprice" not in st.session_state:
        load_sample("Morning")
    st.html("""<div class="intro"><small>ELEC2 &nbsp; / &nbsp; NEW SOUTH WALES</small>
    <h1>Is the electricity price above average?</h1>
    Pick a sample or edit the market inputs. The model compares the current price with the previous 24 hours.</div>""")
    record = {k:st.session_state[k] for k in FIELDS}
    sample = next((k for k,v in SAMPLES.items() if tuple(record.values()) == v), "Custom")
    left, right = st.columns([1.08, 1], gap="medium")
    with left, st.container(border=True, height="stretch", key="inputs"):
        st.html('<div class="panel-title">Market inputs</div>')
        with st.container(horizontal=True, gap="small", key="samples"):
            for name in SAMPLES:
                st.button(name, on_click=load_sample, args=(name,), width="stretch",
                          type="primary" if sample == name else "secondary")
        st.caption("All market values use a scale of 0 to 1.")
        a,b = st.columns(2)
        for col, region, prefix in [(a,"New South Wales","nsw"), (b,"Victoria","vic")]:
            with col:
                st.html(f'<div class="region">{region}</div>')
                for field in ("price", "demand"):
                    st.number_input(field.title(), 0., 1., step=.001 if field=="price" else .01,
                                    format="%.6f", key=prefix+field)
        st.slider("Electricity transfer between states", 0., 1., step=.000001, format="%.3f", key="transfer")
        with st.expander("Time and day"):
            st.slider("Time of day (0 = first interval, 1 = last)", 0., 1., step=.000001, format="%.3f", key="period")
            st.number_input("Day of week (1–7)", 1, 7, key="day")
        run = st.button("Run prediction", type="primary", width="stretch")
    with right, st.container(key="prediction", height="stretch"):
        if run or st.session_state.get("source") != api or "result" not in st.session_state or st.session_state.get("sample"):
            st.session_state.sample = None
            try:
                if api is None:
                    data = preview(record)
                else:
                    with st.spinner("Running prediction..."):
                        response = httpx.post(api+"/predict?preview=true", json={"records":[record]},
                                              headers=headers, timeout=12)
                    data = response.raise_for_status().json()
                st.session_state.source = api
                st.session_state.result = (record, sample, data)
            except httpx.HTTPError:
                st.session_state.pop("result", None)
                st.error("Prediction unavailable. Check the model and API, then try again.")
                return
        previous, name, data = st.session_state.result
        if previous != record:
            st.info("Inputs changed. Run prediction to update the result below.")
        pred = data["predictions"][0]
        up = pred["probability_up"]
        direction = "Above average" if pred["prediction"] else "Below average"
        score = up if pred["prediction"] else 1-up
        st.html(f"""<div class="result" role="status" data-side="{'above' if pred['prediction'] else 'below'}">
        <div class="result-head">{"Previous prediction" if previous != record else "Prediction"}<span>Model v{int(data['model_version'])} &nbsp; / &nbsp; {name}</span></div>
        <div class="reading">
          <div class="ring" style="--score:{score:.2%}"><div><strong>{score:.1%}</strong>Probability</div></div>
          <div class="verdict"><h2>{direction}</h2>Compared with the previous 24-hour average</div>
        </div>
        <div class="split"><span>Above &nbsp; {up:.1%}</span><span>Below &nbsp; {1-up:.1%}</span></div>
        <div class="bar"><div style="width:{up:.2%}"></div></div></div>""")
        with st.container(border=True, height="stretch", key="explain"):
            st.html('<div class="panel-title">How to read this</div>')
            st.write(f"For the {name.lower()} inputs, the model estimates a **{score:.1%} chance** "
                     f"that the current price is **{direction.lower()}**. "
                     "This measures likelihood, not the size of a price change.")
            if api is None:
                st.caption("Demo prediction using the saved ELEC2 model.")
            elif os.getenv("DG_STREAMLIT_WRITES") != "1":
                st.caption("Read-only preview. Use the operator console to save observations.")
            elif pred.get("prediction_id"):
                if pred["prediction_id"] in st.session_state.get("my_predictions", {}):
                    st.success("Saved. Open Live to record the actual result in this session.")
                else:
                    st.success("Prediction saved.")
                st.code(pred["prediction_id"])
            else:
                st.caption("Preview only. Saving scores these inputs again with the active model and adds them to shared live results.")
                if st.button("Save prediction", disabled=previous != record, width="stretch"):
                    try:
                        saved = httpx.post(api + "/predict", json={"records": [record]},
                                           headers=headers, timeout=12).raise_for_status().json()
                        uid = saved["predictions"][0]["prediction_id"]
                        pending = st.session_state.setdefault("my_predictions", {})
                        pending[uid] = (api, name, saved["model_version"])
                        st.session_state.result = (record, sample, saved)
                        st.session_state.pop("monitoring_result", None)
                        st.rerun()
                    except httpx.HTTPError:
                        st.error("Save could not be confirmed. Check Live before retrying.")


def record_outcome(api, headers):
    if os.getenv("DG_STREAMLIT_WRITES") != "1":
        return
    pending = st.session_state.get("my_predictions", {})
    choices = {uid: f"{name} ? v{version} ? {uid[:8]}" for uid, (host, name, version)
               in pending.items() if host == api}
    if "outcome_saved" in st.session_state:
        st.success(st.session_state.pop("outcome_saved"))
    if not choices:
        st.caption("Save a prediction in Predict to record its outcome here. Keep this tab open until you submit it.")
        return
    with st.container(border=True):
        st.subheader("Record an actual outcome")
        uid = st.selectbox("Your saved predictions", list(choices), format_func=choices.get)
        st.caption("Use a verified outcome only. This updates shared accuracy and cannot be edited here.")
        label = st.radio("Where was the actual price relative to the 24-hour average?",
                         ["Above average", "Below average"], index=None, key="label-" + uid)
        if st.button("Submit outcome", disabled=label is None):
            try:
                httpx.post(api + "/labels/" + uid, headers=headers,
                           json={"label": int(label == "Above average")}, timeout=12).raise_for_status()
                del pending[uid]
                st.session_state.outcome_saved = "Outcome recorded. Accuracy has been updated."
                st.session_state.pop("monitoring_result", None)
                st.rerun()
            except httpx.HTTPError:
                st.error("Outcome could not be confirmed. Check the connection and whether it was already recorded.")
