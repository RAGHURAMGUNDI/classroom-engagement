"""Standalone local dashboard. Synthetic demo only until certified exports are available."""
import csv
import io
import streamlit as st
from analyse import analyse, METRICS

st.set_page_config(page_title="Teaching Strategy Analytics", layout="wide")
st.title("Teaching Strategy Analytics")
st.caption("Class-level observable posture changes · descriptive, not causal")
demo = st.checkbox("Use synthetic demonstration", value=True)
metric = st.selectbox("Observable indicator", sorted(METRICS), index=1)
if demo:
    st.warning("SIMULATED DATA — not classroom observations or accuracy evidence.")
    rows, phases = [], []
    for m in range(120):
        board = m % 12 < 6
        rows.append({"minute":m,"insufficient":0,metric:40 if board else 60,
                     metric+"_valid_lower_bound":8})
        phases.append({"minute":m,"phase":"board" if board else "discussion"})
else:
    st.info("Use only disclosure-reviewed class aggregates with certified metric-specific contributor bounds and independent instructor-approved annotations.")
    a = st.file_uploader("Approved aggregate CSV", type="csv")
    b = st.file_uploader("Independent phase annotations CSV", type="csv")
    approved = st.checkbox("I confirm both inputs are approved for this analysis and output review.")
    if not (a and b and approved):
        st.stop()
    try:
        rows = list(csv.DictReader(io.StringIO(a.getvalue().decode("utf-8-sig"))))
        phases = list(csv.DictReader(io.StringIO(b.getvalue().decode("utf-8-sig"))))
    except (UnicodeError, csv.Error):
        st.error("Invalid CSV encoding or format.")
        st.stop()
try:
    results = analyse(rows, phases, metric=metric, window=3)
except (ValueError, KeyError, TypeError):
    st.error("Invalid input schema or annotations.")
    st.stop()
if not results:
    st.info("Insufficient eligible transitions or missing certified contributor bounds. No results released.")
else:
    st.subheader("Three-minute before/after comparisons")
    st.dataframe(results, hide_index=True, use_container_width=True)
    for r in results:
        st.metric(r["from"]+" → "+r["to"], f'{r["mean_delta_pp"]:+.2f} pp',
                  help="Mean change in observable posture percentage, not learning or attention.")
    st.caption("At least five nonoverlapping eligible transitions per displayed category. No confidence intervals: repeated transitions within one lecture are dependent.")
