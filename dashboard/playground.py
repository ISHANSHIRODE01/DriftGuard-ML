"""Interactive ELEC2 scenarios. Previews never create pending observations."""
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
    with st.container(horizontal=True, vertical_alignment="center"):
        st.html("""<div class="brand"><svg width="34" height="34" viewBox="0 0 34 34">
        <rect width="34" height="34" rx="10" fill="#5548ec"/>
        <path d="M6 19h5l4-10 5 16 3-9h5" stroke="white" stroke-width="2.4" fill="none" stroke-linejoin="round"/>
        </svg>DriftGuard</div>""", width="stretch")
        choice = st.segmented_control("Theme", ["Light", "Dark"], default="Light",
                                      selection_mode="single", label_visibility="collapsed",
                                      key="theme_choice")
    if choice:
        st.session_state.palette = choice
    dark = st.session_state.get("palette") == "Dark"
    css = Path(__file__).with_name("style.css").read_text(encoding="utf-8-sig")
    st.html("<style>" + css.replace("MODE", "dark" if dark else "light") + "</style>")
    return dark


def load_sample(name):
    st.session_state.update(dict(zip(FIELDS, SAMPLES[name])))
    st.session_state.sample = name


def playground(api, headers, dark):
    if "nswprice" not in st.session_state:
        load_sample("Morning")
    st.html("""<div class="intro"><small>ELEC2 &nbsp; / &nbsp; ELECTRICITY MARKET</small>
    <h1>Explore a price prediction</h1>
    Pick a sample or edit the inputs to see how the model classifies the New South Wales price.</div>""")
    left, right = st.columns([1.18, 1], gap="medium")
    with left, st.container(border=True, key="inputs"):
        st.subheader("Market inputs")
        with st.container(horizontal=True, gap="small"):
            for name in SAMPLES:
                st.button(name, on_click=load_sample, args=(name,), width="stretch")
        st.caption("Values are scaled from 0 to 1. Use the sample buttons to reset the inputs.")
        a,b = st.columns(2)
        for col, region, prefix in [(a,"New South Wales","nsw"), (b,"Victoria","vic")]:
            with col:
                st.markdown(f"**{region}**")
                for field in ("price", "demand"):
                    st.number_input(field.title(), 0., 1., step=.001 if field=="price" else .01,
                                    format="%.6f", key=prefix+field)
        st.slider("Electricity transfer between states", 0., 1., step=.000001, format="%.3f", key="transfer")
        with st.expander("Time and day"):
            st.slider("Time of day (0 = first interval, 1 = last)", 0., 1., step=.000001, format="%.3f", key="period")
            st.number_input("Day of week (1–7)", 1, 7, key="day")
        run = st.button("Run prediction", type="primary", width="stretch")
    record = {k:st.session_state[k] for k in FIELDS}
    sample = next((k for k,v in SAMPLES.items() if tuple(record.values()) == v), "Custom")
    with right:
        if run or st.session_state.get("source") != api or "result" not in st.session_state or st.session_state.get("sample"):
            st.session_state.sample = None
            try:
                if api is None:
                    data = preview(record)
                else:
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
        st.html(f"""<div class="result"><div class="tag">MODEL V{int(data['model_version'])} &nbsp; / &nbsp; {name.upper()}</div>
        <div class="ring" style="--score:{score:.2%}"><div><strong>{score:.1%}</strong>Model probability</div></div>
        <h2>{direction}</h2>Compared with the previous 24-hour average
        <div class="split"><span>Above &nbsp; {up:.1%}</span><span>Below &nbsp; {1-up:.1%}</span></div>
        <div class="bar"><div style="width:{up:.2%}"></div></div></div>""")
        with st.container(border=True, key="explain"):
            st.markdown("**How to read this**")
            st.write("The percentage is the model’s estimated chance of the selected direction. It doesn’t say how much the price will change.")
            st.caption("Demo prediction using the saved ELEC2 model." if api is None else "Sandbox prediction · Uses the active model without adding to live results.")
