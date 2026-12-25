"""Bounded CSV ingestion and descriptive comparisons for session workspaces."""
import csv
from html import escape
from io import StringIO
import json

import numpy as np
import pandas as pd
from scipy import stats

MAX_BYTES = 2 * 1024 * 1024
MAX_ROWS = 20000
MAX_CELLS = 200000
MIN_OBS = 20


def read_csv(payload):
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError("Choose a nonempty CSV up to 2 MB.")
    try:
        text = payload.decode("utf-8-sig")
        if "\0" in text:
            raise ValueError("Binary files are unsupported. Export a UTF-8 CSV.")
        reader = csv.reader(StringIO(text, newline=""), strict=True)
        names = [v.strip() for v in next(reader, [])]
        if not 1 <= len(names) <= 60 or any(not n or len(n) > 80 for n in names):
            raise ValueError("Use 1 to 60 named columns, up to 80 characters per name.")
        if len(set(names)) != len(names):
            raise ValueError("Duplicate column names. Give each column a unique name.")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(names):
                raise ValueError(f"Check the number of fields at line {reader.line_num}.")
            if len(rows) >= MAX_ROWS or (len(rows)+1)*len(names) > MAX_CELLS:
                raise ValueError("Limit each file to 20,000 rows and 200,000 cells.")
            if any(len(x) > 1024 for x in row):
                raise ValueError("Use at most 1,024 characters per cell.")
            rows.append([v.strip() or None for v in row])
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("Check the UTF-8 encoding and CSV quoting.") from exc
    if not rows:
        raise ValueError("The file has headers but no observations.")
    return pd.DataFrame(rows, columns=names, dtype="string")


def kind(series):
    s = series.dropna()
    if s.empty:
        return "empty"
    if pd.to_numeric(s, errors="coerce").notna().all():
        return "numeric"
    if s.str.lower().isin(["true", "false"]).all():
        return "boolean"
    if s.str.match(r"^\d{4}-\d\d-\d\d").all() and pd.to_datetime(
            s, format="ISO8601", errors="coerce", utc=True).notna().all():
        return "datetime"
    return "categorical"


def profile(frame):
    columns = {}
    for name, series in frame.items():
        dtype = kind(series)
        nonfinite = 0
        if dtype == "numeric":
            nonfinite = int((~np.isfinite(pd.to_numeric(series.dropna()))).sum())
        columns[name] = dict(type=dtype, missing=int(series.isna().sum()),
                             distinct=int(series.nunique()), nonfinite=nonfinite)
    return dict(rows=len(frame), duplicate_rows=int(frame.duplicated().sum()), columns=columns)


def distribution(a, b, numeric):
    if numeric:
        # Shared quantile boundaries retain shifts away from a constant baseline.
        av, bv = (s.astype(float).to_numpy() for s in (a, b))
        values = np.unique(np.concatenate([av, bv]))
        if len(values) <= 12:
            labels = [str(v) for v in values]
            counts = np.array([[(x == v).sum() for v in values] for x in (av, bv)])
        else:
            cuts = np.unique(np.quantile(av, np.arange(1, 10)/10))
            if len(cuts) == 1:
                cuts = np.unique(np.quantile(values, [.1, .3, .5, .7, .9]))
            edges = np.r_[-np.inf, cuts, np.inf]
            counts = np.array([np.histogram(x, bins=edges)[0] for x in (av, bv)])
            labels = [f"Under {hi:.6g}" if np.isneginf(lo) else
                      f"{lo:.6g} and up" if np.isposinf(hi) else
                      f"{lo:.6g} to <{hi:.6g}" for lo, hi in zip(edges, edges[1:])]
    else:
        counts_df = pd.concat([s.value_counts() for s in (a, b)], axis=1).fillna(0)
        labels, counts = list(counts_df.index), counts_df.to_numpy(dtype=float).T
    return labels, counts


def feature(a, b, numeric):
    if numeric:
        a, b = (pd.to_numeric(s).astype(float) for s in (a, b))
    if min(len(a), len(b)) < MIN_OBS:
        return dict(status="Skipped", explanation="Need at least 20 populated values on each side.")
    if not numeric and pd.concat([a, b]).nunique() > 50:
        return dict(status="Skipped", explanation="More than 50 categories. Exclude IDs or group rare values.")
    labels, counts = distribution(a, b, numeric)
    rates = counts / counts.sum(axis=1, keepdims=True)
    diff = rates[1] - rates[0]
    psi = float(np.sum(diff * np.log(np.maximum(rates[1], 1e-6) / np.maximum(rates[0], 1e-6))))
    j = int(np.argmax(abs(diff)))
    detail = dict(labels=labels, reference=rates[0].tolist(), incoming=rates[1].tolist(), psi=psi)
    if len(labels) == 1:
        return dict(**detail, status="Skipped", explanation="Constant in both files.")
    if numeric:
        test = "KS"
        p = stats.ks_2samp(a, b, method="asymp").pvalue
        change = f"Median moved from {a.median():.5g} to {b.median():.5g}."
    else:
        test = "Chi-square"
        result = stats.chi2_contingency(counts, correction=False)
        change = f"Share of {labels[j][:60]!r} moved from {rates[0,j]:.1%} to {rates[1,j]:.1%}."
        if result.expected_freq.min() < 5:
            return dict(**detail, status="Skipped", explanation=change + " Sparse categories. Group rare values before testing.")
        p = result.pvalue
    shifted = p < .05 and psi >= .10
    reason = ("Both thresholds passed." if shifted else
              "The statistical test was inconclusive." if p >= .05 else
              "The measured shift was below the PSI threshold.")
    return dict(**detail, test=test, p_value=float(p), status="Shift" if shifted else "No flag",
                explanation=change + " " + reason)


def compare(reference, incoming, selected, target=None, categorical=()):
    if not selected or set(selected) - set(reference) or target in selected:
        raise ValueError("Choose at least one reference input and exclude the outcome.")
    profiles = [profile(frame) for frame in (reference, incoming)]
    results = {}
    for name in dict.fromkeys(selected):
        left, right = [p["columns"].get(name) for p in profiles]
        reason = None
        if not right:
            reason = "Column absent from the incoming file."
        elif "empty" in (left["type"], right["type"]):
            reason = "All values missing in at least one file."
        elif left["nonfinite"] or right["nonfinite"]:
            reason = "Replace infinite values before comparison."
        elif name not in categorical and left["type"] != right["type"]:
            reason = "Column types differ. Check formatting or treat as categories."
        elif left["type"] == "datetime":
            reason = "Timestamp detected. Derive a comparable time feature first."
        if reason:
            results[name] = dict(status="Skipped", explanation=reason)
            continue
        a, b = reference[name].dropna(), incoming[name].dropna()
        if left["type"] == right["type"] == "boolean":
            a, b = a.str.lower(), b.str.lower()
        results[name] = feature(a, b, left["type"] == "numeric" and name not in categorical)
        m, n = left["missing"]/len(reference), right["missing"]/len(incoming)
        if m or n:
            results[name]["explanation"] += f" Missing values excluded ({m:.1%} vs {n:.1%})."
    tested = sum(r["status"] != "Skipped" for r in results.values())
    flagged = sum(r["status"] == "Shift" for r in results.values())
    return dict(reference=profiles[0], incoming=profiles[1], target=target,
                categorical_overrides=sorted(set(categorical) & set(selected)),
                added=sorted(set(incoming)-set(reference)), removed=sorted(set(reference)-set(incoming)),
                tested=tested, flagged=flagged, skipped=len(results)-tested, features=results,
                rule="KS or chi-square p < 0.05 and PSI >= 0.10. Exploratory, unadjusted for multiple tests.")


def export_json(report):
    return json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False).encode("utf8")


def export_html(name, report):
    def table(headers, rows):
        head = "".join(f"<th>{escape(x)}</th>" for x in headers)
        body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in rows)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>DriftGuard comparison</title>',
             '<style>body{font:16px/1.5 system-ui;max-width:960px;margin:5%;color:#182340}table{border-collapse:collapse;width:100%}th,td{padding:9px;text-align:left;border-bottom:1px solid #ccd;overflow-wrap:anywhere}th{background:#eef1ff}</style>',
             f"<h1>DriftGuard / {escape(name)}</h1>",
             f"<p>{report['flagged']} of {report['tested']} tested inputs flagged. {report['skipped']} skipped.</p>",
             f"<p>{escape(report['rule'])} A shift alone does not establish a loss of accuracy.</p>",
             f"<p>Excluded outcome: {escape(str(report['target']))}</p>",
             table(["Input", "Status", "Test", "p", "PSI", "Explanation"],
                   [[col, r["status"], r.get("test","-"), format(r["p_value"],".3g") if "p_value" in r else "-",
                     format(r["psi"],".3g") if "psi" in r else "-", r["explanation"]]
                    for col,r in report["features"].items()])]
    for side in ("reference", "incoming"):
        info = report[side]
        parts.extend([f"<h2>{side.title()}</h2><p>{info['rows']} rows, {info['duplicate_rows']} duplicate rows</p>",
                      table(["Column","Type","Missing","Distinct","Infinite"],
                            [[k,v["type"],v["missing"],v["distinct"],v["nonfinite"]] for k,v in info["columns"].items()])])
    return "".join(parts + ["</html>"]).encode("utf8")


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
