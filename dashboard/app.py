"""Local dashboard. Run with ./run_dashboard.sh (opens on http://127.0.0.1:8501 only).

Shows only class-level, per-minute numbers. There is no video, no images and
no view of any individual student.
"""

import sqlite3
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ceapp.config import load_config, project_path  # noqa: E402
from ceapp.indicators import INDICATORS, QUALITY  # noqa: E402

SERIES = "#257de0"
ZONE_COLORS = {"front": "#257de0", "middle": "#f47230", "back": "#00b894"}  # validated categorical order

st.set_page_config(page_title="Classroom behaviour indicators", layout="wide")

cfg = load_config()
db_path = project_path(cfg["storage"]["database"])
min_group = cfg["privacy"]["min_group_size"]


@st.cache_data(ttl=10)
def load(db: str):
    if not Path(db).exists():
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    con = sqlite3.connect(db)
    s = pd.read_sql("SELECT * FROM sessions ORDER BY started_at DESC", con)
    m = pd.read_sql("SELECT * FROM minutes ORDER BY session_id, minute", con)
    z = pd.read_sql("SELECT * FROM zone_minutes ORDER BY session_id, minute", con)
    con.close()
    return s, m, z


sessions, minutes, zones = load(str(db_path))

st.title("Classroom behaviour indicators")
st.caption("Observable, class-level behaviour from body pose. These are not measures of attention, "
           "interest or learning, and have not yet been validated against human observers.")

if sessions.empty:
    st.info("No sessions yet. Run `python process_video.py --demo` for a simulated class, "
            "or `python process_video.py --input your_video.mp4 --label \"Test\"`.")
    st.stop()

sessions["started"] = pd.to_datetime(sessions["started_at"], unit="s").dt.strftime("%d %b %Y %H:%M")
names = {r.id: f"#{r.id} · {r.label} · {r.started}" for r in sessions.itertuples()}
sid = st.sidebar.selectbox("Session", list(names), format_func=names.get)
sess = sessions.set_index("id").loc[sid]
st.sidebar.markdown(f"**Model:** {sess['model']} on {sess['device']}  \n**Source:** {sess['source_kind']}  \n"
                    f"**Smallest group shown:** {min_group} people")
if "simulated" in str(sess["source_kind"]):
    st.warning("This session is SIMULATED data for trying the dashboard. Do not use it for results.")

m = minutes[minutes.session_id == sid].copy()
z = zones[zones.session_id == sid].copy()
if m.empty:
    st.warning("This session has no saved minutes.")
    st.stop()

ok = m[m.insufficient == 0]
tab_over, tab_zone, tab_quality, tab_about, tab_export = st.tabs(
    ["Timeline", "Room zones", "Data quality & system", "What the numbers mean", "Export / delete"])


def line(df, col, title, unit, y_domain=None, fmt=".1f"):
    """One indicator over time. Missing minutes (too few people) show as gaps."""
    scale = alt.Scale(domain=y_domain) if y_domain else alt.Scale(zero=True)
    return (
        alt.Chart(df, title=alt.TitleParams(title, anchor="start", fontSize=14))
        .mark_line(color=SERIES, strokeWidth=2, interpolate="linear",
                   point=alt.OverlayMarkDef(color=SERIES, size=60, opacity=0))
        .encode(
            x=alt.X("minute:Q", title="Minute of session"),
            y=alt.Y(f"{col}:Q", title=unit, scale=scale, axis=alt.Axis(format=fmt, tickCount=5)),
            tooltip=[alt.Tooltip("minute:Q", title="Minute"), alt.Tooltip(f"{col}:Q", title=title, format=fmt),
                     alt.Tooltip("people_mean:Q", title="People visible", format=".1f")])
        .properties(height=200)
    )


with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Minutes analysed", len(m))
    c2.metric("Avg people visible", f"{m.people_mean.mean():.1f}")
    c3.metric("Minutes with enough data", f"{len(ok)} / {len(m)}")
    c4.metric("Hand raises (total)", int(ok.hand_raises.sum()) if len(ok) else 0)

    base_n = min(5, len(ok))
    if base_n:
        st.markdown(f"**Change compared with the first {base_n} usable minutes** (session's own baseline)")
        cols = st.columns(4)
        for col, key in zip(cols, ["facing_front_pct", "head_up_pct", "looking_down_pct", "movement"]):
            first, rest = ok[key].head(base_n).mean(), ok[key].iloc[base_n:].mean()
            if pd.notna(first) and pd.notna(rest):
                fmt = "{:.1f}" if key != "movement" else "{:.3f}"
                col.metric(INDICATORS[key]["label"], fmt.format(rest), fmt.format(rest - first), delta_color="off")

    if (m.insufficient == 1).any():
        st.caption(f"Gaps in the lines = minutes with fewer than {min_group} people visible, hidden on purpose.")
    left, right = st.columns(2)
    keys = ["facing_front_pct", "head_up_pct", "looking_down_pct", "hand_raises", "movement", "sync_peak"]
    for i, key in enumerate(keys):
        d = INDICATORS[key]
        dom = [0, 100] if key.endswith("_pct") else ([0, 1] if key == "sync_peak" else None)
        fmt = ".2f" if key in ("movement", "sync_peak") else ".0f"
        (left if i % 2 == 0 else right).altair_chart(line(m, key, d["label"], d["unit"], dom, fmt),
                                                     width="stretch", height=240)
    st.altair_chart(
        alt.Chart(m).mark_area(color="#9c9c9c", opacity=0.35, line={"color": "#6e6e6e"}).encode(
            x=alt.X("minute:Q", title="Minute of session"),
            y=alt.Y("people_mean:Q", title="People visible"),
            tooltip=["minute", alt.Tooltip("people_mean", format=".1f")])
        .properties(height=140, title=alt.TitleParams("Coverage: people visible each minute", anchor="start",
                                                       fontSize=14)),
        width="stretch", height=180)

with tab_zone:
    st.markdown("Average per zone across the session. Zones are set by height in the image "
                f"(config `zones`). A zone with fewer than {min_group} people in a minute is left out.")
    zk = st.selectbox("Indicator", ["facing_front_pct", "head_up_pct", "looking_down_pct", "movement"],
                      format_func=lambda k: INDICATORS[k]["label"])
    zz = z[z.insufficient == 0].groupby("zone", as_index=False).agg(value=(zk, "mean"), people=("people_mean", "mean"),
                                                                    minutes=("minute", "count"))
    if zz.empty:
        st.info("Not enough people in any zone to show results.")
    else:
        zz["zone"] = pd.Categorical(zz["zone"], ["front", "middle", "back"])
        st.altair_chart(
            alt.Chart(zz).mark_bar(cornerRadiusEnd=4, size=36).encode(
                y=alt.Y("zone:N", sort=["front", "middle", "back"], title=None),
                x=alt.X("value:Q", title=INDICATORS[zk]["unit"]),
                color=alt.Color("zone:N", scale=alt.Scale(domain=list(ZONE_COLORS), range=list(ZONE_COLORS.values())),
                                legend=None),
                tooltip=["zone", alt.Tooltip("value", format=".1f"), alt.Tooltip("people", format=".1f"), "minutes"])
            .properties(height=180), width="stretch", height=200)
        st.dataframe(zz.rename(columns={"value": INDICATORS[zk]["label"], "people": "avg people"}).round(2),
                     hide_index=True)

with tab_quality:
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Avg model confidence", f"{m.kpt_conf_mean.mean():.2f}" if m.kpt_conf_mean.notna().any() else "–")
    q2.metric("Upper-body points missing", f"{m.missing_kpt_pct.mean():.1f}%" if m.missing_kpt_pct.notna().any() else "–")
    q3.metric("Processing speed", f"{m.fps.mean():.1f} fps" if m.fps.notna().any() else "–")
    q4.metric("Pose time per frame (p95)", f"{m.latency_ms_p95.mean():.0f} ms" if m.latency_ms_p95.notna().any() else "–")
    h1, h2, h3 = st.columns(3)
    h1.metric("CPU use", f"{m.cpu_pct.mean():.0f}%" if m.cpu_pct.notna().any() else "–")
    h2.metric("Memory (this program)", f"{m.mem_mb.mean():.0f} MB" if m.mem_mb.notna().any() else "–")
    h3.metric("GPU use", f"{m.gpu_pct.mean():.0f}%" if m.gpu_pct.notna().any() else "no NVIDIA GPU")
    cols = ["minute", "people_mean", "people_max", "coverage_pct", "kpt_conf_mean", "missing_kpt_pct",
            "upright_measurable_pct", "fps", "latency_ms_p95", "cpu_pct", "mem_mb", "gpu_pct", "insufficient"]
    st.dataframe(m[cols], hide_index=True, width="stretch")
    with st.expander("What these columns mean"):
        for k, v in QUALITY.items():
            st.markdown(f"- **{k}**: {v}")

with tab_about:
    for key, d in INDICATORS.items():
        st.markdown(f"#### {d['label']}  \n*{d['unit']}*")
        st.markdown(f"**How it is calculated:** {d['how']}")
        st.markdown(f"**What it does NOT mean:** {d['not']}")
    st.markdown("---\nAll thresholds live in `config.yaml` and are starting guesses until checked against "
                "human observer ratings.")

with tab_export:
    st.download_button("Download per-minute numbers (CSV)", m.drop(columns=["session_id"]).to_csv(index=False),
                       file_name=f"session_{sid}_minutes.csv", mime="text/csv")
    st.download_button("Download zone numbers (CSV)", z.drop(columns=["session_id"]).to_csv(index=False),
                       file_name=f"session_{sid}_zones.csv", mime="text/csv")
    st.markdown("---")
    st.markdown("**Delete this session** (cannot be undone).")
    if st.checkbox("I want to delete this session"):
        if st.button("Delete now", type="primary"):
            con = sqlite3.connect(str(db_path))
            con.execute("PRAGMA foreign_keys = ON")
            con.execute("DELETE FROM sessions WHERE id=?", (int(sid),))
            con.commit()
            con.close()
            load.clear()
            st.success("Deleted.")
            st.rerun()
