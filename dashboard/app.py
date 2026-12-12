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

from ceapp import disclosure, storage  # noqa: E402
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
    con = storage.connect(Path(db))  # also adds any new columns to an older database
    # Everything shown or exported has passed small-group suppression, also for
    # databases written by an older version.
    disclosure.sanitize_database(con, min_group)
    s = pd.read_sql("SELECT * FROM sessions ORDER BY started_at DESC", con)
    m = pd.read_sql("SELECT * FROM minutes ORDER BY session_id, minute", con)
    z = pd.read_sql("SELECT * FROM zone_minutes ORDER BY session_id, minute", con)
    con.close()
    return s, m, z


@st.cache_data(ttl=10)
def load_table(db: str, table: str, session_id: int) -> pd.DataFrame:
    con = sqlite3.connect(db)
    try:
        return pd.read_sql(f"SELECT * FROM {table} WHERE session_id=?", con, params=(int(session_id),))
    except Exception:
        return pd.DataFrame()
    finally:
        con.close()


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
(tab_over, tab_phase, tab_sync, tab_space, tab_change, tab_zone, tab_quality, tab_about,
 tab_export) = st.tabs(["Timeline", "Phases & actions", "Synchrony & teacher response", "Spatial participation",
                        "Change points", "Room zones", "Data quality & system", "What the numbers mean",
                        "Export / delete"])
PHASE_COLORS = {"lecture": "#257de0", "individual_work": "#f47230", "discussion": "#00b894", "qa": "#f2a600",
                "transition": "#9c9c9c"}


def line(df, col, title, unit, y_domain=None, fmt=".1f"):
    """One indicator over time, with its 95% interval as a band when available (F8)."""
    scale = alt.Scale(domain=y_domain) if y_domain else alt.Scale(zero=True)
    base = alt.Chart(df, title=alt.TitleParams(title, anchor="start", fontSize=14)).encode(
        x=alt.X("minute:Q", title="Minute of session"))
    tips = [alt.Tooltip("minute:Q", title="Minute"), alt.Tooltip(f"{col}:Q", title=title, format=fmt),
            alt.Tooltip("people_mean:Q", title="People visible", format=".1f")]
    lo, hi = col.replace("_pct", "_ci_low"), col.replace("_pct", "_ci_high")
    layers = []
    if lo in df.columns and df[lo].notna().any():
        tips += [alt.Tooltip(f"{lo}:Q", title="95% low", format=".0f"), alt.Tooltip(f"{hi}:Q", title="95% high", format=".0f")]
        layers.append(base.mark_area(color=SERIES, opacity=0.15).encode(
            y=alt.Y(f"{lo}:Q", scale=scale, title=unit), y2=f"{hi}:Q"))
    layers.append(base.mark_line(color=SERIES, strokeWidth=2, interpolate="linear",
                                 point=alt.OverlayMarkDef(color=SERIES, size=60, opacity=0)).encode(
        y=alt.Y(f"{col}:Q", title=unit, scale=scale, axis=alt.Axis(format=fmt, tickCount=5)), tooltip=tips))
    return alt.layer(*layers).properties(height=200)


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
    st.caption("Shaded bands = 95% uncertainty interval. Wide bands mean few people or unsure body points.")
    if "uncertain" in m and (m.uncertain == 1).any():
        st.caption(f"{int((m.uncertain == 1).sum())} minute(s) flagged uncertain (interval too wide).")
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

with tab_phase:
    st.markdown("**Lecture phase per minute** (F1). Taken from the instructor's schedule if given, otherwise "
                "inferred from class-level signals, which is a hypothesis to check against observers.")
    if "phase" in m and m.phase.notna().any():
        ph = m[["minute", "phase", "phase_source", "phase_confidence", "phase_consistent_pct"]].copy()
        st.altair_chart(alt.Chart(ph).mark_rect(height=28).encode(
            x=alt.X("minute:O", title="Minute of session", axis=alt.Axis(labelAngle=0, values=list(range(0, len(ph), 5)))),
            color=alt.Color("phase:N", scale=alt.Scale(domain=list(PHASE_COLORS), range=list(PHASE_COLORS.values())),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["minute", "phase", "phase_source", "phase_confidence", "phase_consistent_pct"])
            .properties(height=60), width="stretch", height=110)
        st.altair_chart(line(m, "phase_consistent_pct", "Phase-consistent posture (% of students)",
                             "% of students", [0, 100], ".0f"), width="stretch", height=240)
        st.caption("Lecture: head up and facing the board. Individual work: head down. Discussion: turned to peers. "
                   "Q&A: head up. Not computed during transitions.")
    st.markdown("**Recognised actions per minute** (F5): from 3-second skeleton windows, counted once per start.")
    acts = {"act_hand_raise": "Hand raise", "act_stretch": "Stretch (not a hand raise)", "act_stand_up": "Stand up",
            "act_writing": "Writing (starts)", "act_turn_to_peer": "Turn to peer"}
    have = [c for c in acts if c in m]
    if have:
        long = ok.melt(id_vars="minute", value_vars=have, var_name="action", value_name="count")
        long["action"] = long["action"].map(acts)
        st.dataframe(long.groupby("action", as_index=False)["count"].sum().rename(columns={"count": "total"}),
                     hide_index=True)
        st.altair_chart(line(m, "writing_pct", "Writing-like activity", "% of student-frames", [0, 100], ".0f"),
                        width="stretch", height=240)

with tab_sync:
    st.markdown("**Collective synchrony** (F3). Group synchrony index Q: 1 = the class changes together, "
                "near 0 = students change independently.")
    left, right = st.columns(2)
    if "sync_head_q" in m:
        left.altair_chart(line(m, "sync_head_q", "Synchrony of head direction (Q)", "0 to 1", [0, 1], ".2f"),
                          width="stretch", height=240)
        right.altair_chart(line(m, "sync_motion_q", "Synchrony of movement (Q)", "0 to 1", [0, 1], ".2f"),
                           width="stretch", height=240)
        lag = ok.sync_lag_back_s.dropna() if "sync_lag_back_s" in ok else pd.Series(dtype=float)
        c1, c2 = st.columns(2)
        c1.metric("Collective transitions (whole session)", int(ok.collective_transitions.fillna(0).sum()))
        c2.metric("Typical back-row lag vs front", f"{lag.median():+.1f} s" if len(lag) else "–")
    st.markdown("---\n**Teacher-student response** (F4). Change in class behaviour in the 2-20 s after each kind of "
                "event, compared with random moments (permutation test).")
    resp = load_table(str(db_path), "response_events", sid)
    if resp.empty:
        st.info("No teacher events in this session. Set `teacher.region` (camera view of the teacher) or "
                "`teacher.events_csv` (slide-change / question log) in config.yaml.")
    else:
        resp["label"] = resp.event_type.str.replace("_", " ") + " → " + resp.indicator.str.replace("_", " ")
        resp["significant"] = resp.p_value < 0.05
        shares = resp[resp.indicator != "movement"]
        st.altair_chart(alt.layer(
            alt.Chart(shares).mark_rule(color="#6e6e6e").encode(
                y=alt.Y("label:N", title=None, sort=None, axis=alt.Axis(labelLimit=320)),
                x=alt.X("ci_low:Q", title="Change (percentage points)"),
                x2="ci_high:Q"),
            alt.Chart(shares).mark_point(filled=True, size=90).encode(
                y=alt.Y("label:N", sort=None), x="delta:Q",
                color=alt.Color("significant:N", scale=alt.Scale(domain=[True, False], range=[SERIES, "#9c9c9c"]),
                                legend=alt.Legend(title="p < 0.05", orient="top")),
                tooltip=["event_type", "indicator", "n_events", alt.Tooltip("delta", format=".1f"),
                         alt.Tooltip("p_value", format=".3f"), "peak_latency_s"]),
            alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(x="x:Q"),
        ).properties(height=max(160, 26 * len(shares))), width="stretch", height=max(200, 30 * len(shares)))
        st.dataframe(resp.drop(columns=["session_id", "label"]), hide_index=True, width="stretch")
    tp = ok[["teacher_present_pct", "teacher_moving_pct"]].mean() if "teacher_present_pct" in ok else None
    if tp is not None and pd.notna(tp.teacher_present_pct):
        st.caption(f"Teacher visible {tp.teacher_present_pct:.0f}% of the time, moving {tp.teacher_moving_pct:.0f}% "
                   "of that. The teacher is recognised by position only.")

with tab_space:
    st.markdown(f"**Spatial participation** (F7). The room is split into a grid; cells with fewer than "
                f"{min_group} people are never shown. Gini 0 = even across the room, higher = concentrated.")
    sw_ = load_table(str(db_path), "spatial_windows", sid)
    cells = load_table(str(db_path), "spatial_cells", sid)
    if sw_.empty:
        st.info("Not enough data for spatial windows yet.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Gini, head up (avg)", f"{sw_.gini_head_up.mean():.2f}" if sw_.gini_head_up.notna().any() else "–")
        c2.metric("Gini, hand raises (avg)", f"{sw_.gini_hands.mean():.2f}" if sw_.gini_hands.notna().any() else "–")
        c3.metric("Front-to-back gradient", f"{sw_.front_back_gradient.mean():+.1f} pts/row"
                  if sw_.front_back_gradient.notna().any() else "–")
        if not cells.empty:
            agg = cells.groupby(["row", "col"], as_index=False).agg(head_up_pct=("head_up_pct", "mean"),
                                                                     hand_rate=("hand_rate", "mean"),
                                                                     people=("people_mean", "mean"))
            agg["row_label"] = agg.row.map(lambda r: ["front", "middle", "back", "row 4", "row 5"][r] if r < 5 else f"row {r}")
            st.altair_chart(alt.Chart(agg).mark_rect(stroke="white", strokeWidth=2).encode(
                x=alt.X("col:O", title="Left -> right (as seen from the board)"),
                y=alt.Y("row_label:N", title=None, sort=["back", "middle", "front"]),
                color=alt.Color("head_up_pct:Q", title="Head up %", scale=alt.Scale(scheme="blues", domain=[0, 100])),
                tooltip=["row_label", "col", alt.Tooltip("head_up_pct", format=".0f"),
                         alt.Tooltip("hand_rate", format=".3f", title="hand raises / person-minute"),
                         alt.Tooltip("people", format=".1f")]).properties(height=220), width="stretch", height=260)
        st.dataframe(sw_.drop(columns=["session_id"]), hide_index=True, width="stretch")

with tab_change:
    st.markdown("**Change points** (F10): moments where class behaviour moved to a new level and stayed there "
                "for at least a minute (PELT on 10-second bins). They show when, not why.")
    cp = load_table(str(db_path), "change_points", sid)
    if cp.empty:
        st.info("No sustained changes found in this session.")
    else:
        cp["minute"] = cp.t_s / 60
        pick = st.selectbox("Indicator", sorted(cp.indicator.unique()), key="cp_ind")
        col = {"head_up": "head_up_pct", "facing_front": "facing_front_pct", "looking_down": "looking_down_pct",
               "movement": "movement"}[pick]
        rules = alt.Chart(cp[cp.indicator == pick]).mark_rule(color="#ec4647", strokeWidth=2, strokeDash=[5, 3]).encode(
            x="minute:Q", tooltip=[alt.Tooltip("minute", format=".1f"), alt.Tooltip("mean_before", format=".1f"),
                                   alt.Tooltip("mean_after", format=".1f"), alt.Tooltip("strength", format=".1f")])
        st.altair_chart(alt.layer(line(m, col, INDICATORS[col]["label"], INDICATORS[col]["unit"],
                                       [0, 100] if col.endswith("_pct") else None), rules),
                        width="stretch", height=260)
        st.dataframe(cp.drop(columns=["session_id"]).round(2), hide_index=True, width="stretch")
    if "cusum_head_up" in m:
        al = m[(m.cusum_head_up.fillna(0) != 0) | (m.cusum_facing_front.fillna(0) != 0)]
        st.caption(f"Live alerts (CUSUM) during the session: {len(al)} minute(s)."
                   + (" Minutes: " + ", ".join(map(str, al.minute.tolist())) if len(al) else ""))
    if "z_head_up" in m and m.z_head_up.notna().any():
        st.markdown("**Adaptive baseline** (F6): each minute compared with the class's own recent level (z-score).")
        st.altair_chart(line(m, "z_head_up", "Head up vs recent level", "z-score", None, ".1f"), width="stretch", height=240)
        st.caption(f"Head-up threshold after calibration: {m.head_up_threshold.dropna().iloc[-1]:.2f} shoulder-widths "
                   "(adapted to this camera).")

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
    if "occlusion_pct" in m:
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Partly hidden (occlusion)", f"{m.occlusion_pct.mean():.0f}%" if m.occlusion_pct.notna().any() else "–")
        o2.metric("Seen by 2+ cameras", f"{m.multi_view_pct.mean():.0f}%" if m.multi_view_pct.notna().any() else "–")
        o3.metric("Unknown posture (hidden parts)", f"{m.unknown_pct.mean():.0f}%" if m.unknown_pct.notna().any() else "–")
        o4.metric("Accessibility-excluded", f"{m.excluded_pct.mean():.0f}%" if m.excluded_pct.notna().any() else "–")
        a1, a2, a3 = st.columns(3)
        a1.metric("Analysis rate (adaptive)", f"{m.sample_fps_avg.mean():.1f} fps" if m.sample_fps_avg.notna().any() else "–")
        a2.metric("Frame scale used", f"{m.scale_avg.mean():.2f}" if m.scale_avg.notna().any() else "–")
        a3.metric("Tiled detection", f"{m.tiling_pct.mean():.0f}% of frames" if m.tiling_pct.notna().any() else "–")
    h1, h2, h3 = st.columns(3)
    h1.metric("CPU use", f"{m.cpu_pct.mean():.0f}%" if m.cpu_pct.notna().any() else "–")
    h2.metric("Memory (this program)", f"{m.mem_mb.mean():.0f} MB" if m.mem_mb.notna().any() else "–")
    h3.metric("GPU use", f"{m.gpu_pct.mean():.0f}%" if m.gpu_pct.notna().any() else "no NVIDIA GPU")
    cols = [c for c in ["minute", "people_mean", "people_max", "coverage_pct", "kpt_conf_mean", "missing_kpt_pct",
            "occlusion_pct", "multi_view_pct", "unknown_pct", "upright_measurable_pct", "fps", "sample_fps_avg",
            "scale_avg", "tiling_pct", "latency_ms_p95", "cpu_pct", "mem_mb", "gpu_pct", "insufficient", "uncertain"]
            if c in m]
    st.dataframe(m[cols], hide_index=True, width="stretch")
    with st.expander("What these columns mean"):
        for k, v in QUALITY.items():
            st.markdown(f"- **{k}**: {v}")

with tab_about:
    st.markdown("**Kinds of number.** *Measurement*: a fixed geometric rule on body points. *Derived*: a statistic "
                "of measurements. *Inferred*: depends on an interpretation step (an inferred phase or a recognised "
                "activity pattern) and is a hypothesis until checked against human observers.")
    for key, d in INDICATORS.items():
        st.markdown(f"#### {d['label']}  \n*{d['unit']}* · **{d['kind']}**")
        st.markdown(f"**How it is calculated:** {d['how']}")
        st.markdown(f"**What it does NOT mean:** {d['not']}")
    st.markdown("---\nAll thresholds live in `config.yaml` and are starting guesses until checked against "
                "human observer ratings.")

with tab_export:
    st.caption("Exports contain only the stored class-level values, after the same small-group "
               "suppression as the database (cells for fewer than the minimum group are empty).")
    st.caption("Column names are database identifiers (e.g. head_up_pct = 'head raised' share); see the "
               "'What the numbers mean' tab and docs/indicators.md for definitions. None of them measures "
               "attention, engagement or learning.")
    st.download_button("Download per-minute numbers (CSV)", m.drop(columns=["session_id"]).to_csv(index=False),
                       file_name=f"session_{sid}_minutes.csv", mime="text/csv")
    st.download_button("Download zone numbers (CSV)", z.drop(columns=["session_id"]).to_csv(index=False),
                       file_name=f"session_{sid}_zones.csv", mime="text/csv")
    st.markdown("---")
    st.markdown("**Delete this session** (cannot be undone).")
    if st.checkbox("I want to delete this session"):
        if st.button("Delete now", type="primary"):
            con = storage.connect(db_path)
            storage.delete_session(con, int(sid))   # cascades to every table, then VACUUM
            con.close()
            load.clear()
            st.success("Deleted.")
            st.rerun()
