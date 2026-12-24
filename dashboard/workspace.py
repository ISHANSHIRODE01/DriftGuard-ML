"""Session-only CSV comparisons. No upload data goes to the shared model registry."""
from html import escape
import uuid

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.drift.workspace import compare, export_html, export_json, profile, read_csv


def sample():
    rng = np.random.default_rng(12)

    def rows(new):
        return pd.DataFrame({
            "visits": rng.poisson(7 if new else 4, 400),
            "device": rng.choice(["Mobile", "Desktop"], 400, p=[.78, .22] if new else [.5, .5]),
            "minutes": rng.normal(25, 3, 400).round(2),
            "converted": rng.random(400) < .2,
        }).to_csv(index=False).encode()
    return read_csv(rows(False)), read_csv(rows(True))


def quality(ref, inc):
    a, b = profile(ref), profile(inc)
    records = []
    for name in dict.fromkeys([*ref, *inc]):
        x, y = (d["columns"].get(name) for d in (a, b))
        issues = []
        if not x or not y:
            issues.append("New" if y else "Removed")
        elif x["type"] != y["type"]:
            issues.append("Type changed")
        for item in (x, y):
            if item:
                if item["nonfinite"]:
                    issues.append("Infinite")
                if item["missing"]:
                    issues.append("Missing values")
                if item["distinct"] == 1:
                    issues.append("Constant")
        records.append({"Column": name, "Reference": x["type"] if x else "-",
                        "Incoming": y["type"] if y else "-", "Checks": ", ".join(dict.fromkeys(issues)) or "OK",
                        "Missing before": x["missing"] if x else None,
                        "Missing now": y["missing"] if y else None})
    for title, info in (("Reference", a), ("Incoming", b)):
        st.caption(f"{title} · {info['rows']:,} rows · {len(info['columns'])} columns · {info['duplicate_rows']} duplicate rows")
    st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch")
    return a


def show_report(name, report, dark, key):
    features = report["features"]
    st.subheader("What changed?")
    st.caption(f"{report['reference']['rows']:,} reference rows vs. {report['incoming']['rows']:,} incoming rows")
    a, b, c = st.columns(3)
    a.metric("Inputs flagged", report["flagged"], border=False)
    b.metric("Inputs tested", report["tested"], border=False)
    c.metric("Skipped", report["skipped"], border=False)
    if not report["tested"]:
        st.warning("No valid comparisons. Check the skipped inputs and file formats.")
    elif report["flagged"]:
        st.write("Some inputs changed. Check data collection and recent business changes before deciding whether to retrain.")
    else:
        st.write("No tested input crossed both thresholds. Review missing values and skipped columns separately.")
    order = sorted(features, key=lambda n: (["Shift", "No flag", "Skipped"].index(features[n]["status"]),
                                            -features[n].get("psi", 0)))
    table, graph = st.columns([1, 1.22], gap="medium")
    with table, st.container(border=True, key="feature_table"):
        st.subheader("Input checks")
        rows = []
        for col in order:
            entry = features[col]
            badge = {"Shift": "shift", "No flag": "stable", "Skipped": "skip"}[entry["status"]]
            psi = format(entry["psi"], ".3f") if "psi" in entry else "-"
            prob = format(entry["p_value"], ".3g") if "p_value" in entry else "-"
            rows.append(f"""<tr><th scope="row">{escape(col)}</th>
                <td><span class="{badge}">{escape(entry['status'])}</span></td>
                <td>{escape(entry.get('test', '-'))}</td><td>{psi}</td><td>{prob}</td></tr>""")
        st.html('<div class="checks"><table><thead><tr><th>Input</th><th>Result</th>'
                '<th>Test</th><th>PSI</th><th>p-value</th></tr></thead><tbody>'
                + "".join(rows) + "</tbody></table></div>")
        with st.expander("How to interpret a flag"):
            st.write("The statistical test checks for evidence of a difference. The population stability index (PSI) measures its size. Both must pass to flag a shift.")
            st.write(report["rule"])
            st.write("Numbers use a two-sample KS test. Categories use chi-square. A shift alone does not tell us whether predictions got worse.")
    with graph, st.container(border=True, key="feature_chart"):
        st.subheader("Value distributions")
        field = st.selectbox("Explore an input", order, key="explore-"+key)
        result = features[field]
        st.html('<div class="explanation">' + escape(result["explanation"]) + "</div>")
        if "labels" in result:
            fig = go.Figure()
            for label, color in (("Reference", "#a99aff" if dark else "#6551d5"), ("Incoming", "#52dfc7" if dark else "#00796c")):
                fig.add_bar(name=label, x=[escape(v) for v in result["labels"]],
                            y=result[label.lower()], marker_color=color,
                            hovertemplate="%{x}<br>%{y:.1%}<extra>"+label+"</extra>")
            fig.update_layout(barmode="group", height=350, margin=dict(t=8,l=5,r=5,b=8),
                              legend=dict(orientation="h",y=1.18), yaxis_tickformat=".0%",
                              xaxis_type="category", font_color="#bac7df" if dark else "#41516a",
                              template="plotly_dark" if dark else "plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo":False})
            st.caption("Each bar shows a share of non-empty values. Hover for percentages.")
    st.caption("Downloads include column names, statistics and category information. Review before sharing.")
    a, b = st.columns(2)
    a.download_button("Download readable report", export_html(name, report), "drift-report.html",
                      mime="text/html", on_click="ignore", width="stretch")
    b.download_button("Download JSON", export_json(report), "drift-report.json",
                      mime="application/json", on_click="ignore", width="stretch")


def create_project(projects):
    if len(projects) >= 5:
        st.info("Remove an existing project to create another. Each session holds five projects.")
        return
    token = st.session_state.setdefault("new_csv_id", uuid.uuid4().hex)
    files, guide = st.columns([1.65, 1], gap="medium")
    with files, st.container(border=True, height="stretch", key="upload_files"):
        st.subheader("Upload datasets")
        name = st.text_input("Project name", placeholder="Customer activity", max_chars=60, key="name-"+token).strip()
        a, b = st.columns(2)
        upload = a.file_uploader("Reference CSV · typical data", type="csv", max_upload_size=2, key="ref-"+token)
        incoming = b.file_uploader("Incoming CSV · recent data", type="csv", max_upload_size=2, key="inc-"+token)
        st.caption("UTF-8, comma-separated, matching column names. Up to 2 MB, 60 columns, 20,000 rows and 200,000 cells per file.")
        create = st.button("Create project", type="primary", disabled=not (upload and incoming), width="stretch")
    with guide, st.container(border=True, height="stretch", key="guide"):
        st.subheader("Try a sample comparison")
        st.write("Explore two groups of 400 customer visits. See how visit frequency, device use and time spent changed.")
        st.html("""<div class="sample-chart">
          <div><span>Reference</span><b>Median of 4 visits</b></div><i style="width:50%"></i>
          <div><span>Incoming</span><b>Median of 7 visits</b></div><i style="width:87.5%"></i>
        </div>""")
        example = st.button("Try sample data", width="stretch")
    if not (create or example):
        return
    if example:
        ref, inc = sample()
        name = next(x for x in ["Sample activity"]+[f"Sample activity {i}" for i in range(2,6)] if x not in projects)
    else:
        if not name:
            st.error("Enter a project name first.")
            return
        if name.casefold() in (n.casefold() for n in projects):
            st.error("This name is already in use. Choose another.")
            return
        try:
            ref, inc = read_csv(upload.getvalue()), read_csv(incoming.getvalue())
        except ValueError as exc:
            st.error(str(exc))
            return
    record = dict(key=token, ref=ref, inc=inc, target=None, report=None, selected=None, categories=[])
    if example:
        record.update(target="converted", selected=["visits","device","minutes"])
        record["report"] = compare(ref, inc, record["selected"], "converted")
    projects[name] = record
    del st.session_state.new_csv_id
    st.session_state.open_project = name
    st.rerun()


def workspace(dark):
    projects = st.session_state.setdefault("csv_workspaces", {})
    if "open_project" in st.session_state:
        st.session_state.project_picker = st.session_state.pop("open_project")
    title, picker = st.columns([2, 1], vertical_alignment="center")
    title.html("""<div class="intro"><small>DATA MONITORING</small><h1>Compare two datasets</h1>
    Check what changed between a reference period and a recent one.</div>""")
    name = picker.selectbox("Monitoring project", [None, *projects], format_func=lambda v: v or "+ New project",
                        key="project_picker")
    st.caption("Use non-sensitive files. The server processes them for this session only. Download your report before reloading.")
    if not name:
        create_project(projects)
        return
    item = projects[name]
    key = item["key"]
    manage, schema_panel, configure = st.columns(3) if item["report"] else (st, st, st)
    with manage.expander("Manage project"):
        replacement = st.file_uploader("Replace incoming CSV", type="csv", max_upload_size=2, key="replace-"+key)
        if st.button("Use new incoming data", disabled=replacement is None):
            try:
                item.update(inc=read_csv(replacement.getvalue()), report=None, key=uuid.uuid4().hex)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.rerun()
        confirm = st.checkbox("Remove this project and its in-session report", key="confirm-"+key)
        if st.button("Remove project", disabled=not confirm):
            del projects[name]
            st.session_state.open_project = None
            st.rerun()
    ref, inc = item["ref"], item["inc"]
    changes = set(ref).symmetric_difference(inc)
    if changes:
        st.warning(f"{len(changes)} column names differ between files. Review the schema before interpreting results.")
    with schema_panel.expander("Schema and data quality", expanded=item["report"] is None):
        schema = quality(ref, inc)
    choices = [None, *ref]
    with configure.expander("Choose inputs and outcome", expanded=item["report"] is None):
        target = st.selectbox("Outcome column to exclude (optional)", choices,
                              index=choices.index(item["target"]), format_func=lambda x: x or "No outcome",
                              key="target-"+key)
        options = [x for x in ref if x != target]
        defaults = item["selected"] if item["selected"] is not None else [
            n for n in options if n in inc and schema["columns"][n]["type"] not in ("empty","datetime")
            and n.lower() != "id" and not n.lower().endswith("_id")]
        selected = st.multiselect("Inputs to monitor", options, default=[x for x in defaults if x in options],
                                  key="fields-"+key, help="Exclude names, identifiers and timestamps.")
        categories = st.multiselect("Treat as categories (optional)", selected,
                                    default=[x for x in item["categories"] if x in selected],
                                    key="categories-"+key, help="Use for numeric codes such as plan type.")
        if st.button("Compare datasets", type="primary", disabled=not selected):
            item.update(target=target, selected=selected, categories=categories,
                        report=compare(ref, inc, selected, target, categories))
    if item["report"] and (target, selected, categories) == (item["target"], item["selected"], item["categories"]):
        show_report(name, item["report"], dark, key)
    elif item["report"]:
        st.info("Run the comparison again to apply your new selection.")
