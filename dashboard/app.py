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
SERIES_PALETTE = ["#257de0", "#f47230", "#00b894"]   # validated categorical order (first three: all-pairs safe)
ZONE_COLORS = {"front": "#257de0", "middle": "#f47230", "back": "#00b894"}  # validated categorical order

st.set_page_config(page_title="Classroom behaviour indicators", layout="wide")

cfg = load_config()
import os  # noqa: E402
db_path = Path(os.environ["CEAPP_DB"]) if os.environ.get("CEAPP_DB") else project_path(cfg["storage"]["database"])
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
sid = st.sidebar.selectbox("Session", list(names), format_func=names.get,
                           index=min(int(os.environ.get("CEAPP_SESSION_INDEX", 0)), len(names) - 1))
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
(tab_over, tab_mm, tab_strategy, tab_phase, tab_sync, tab_space, tab_change, tab_zone, tab_quality, tab_about,
 tab_export) = st.tabs(["Timeline", "Multimodal timeline", "Teaching Strategy Analytics", "Phases & actions",
                        "Synchrony & teacher response", "Spatial participation", "Change points", "Room zones",
                        "Data quality & system", "What the numbers mean", "Export / delete"])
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

ACT_LABEL = {"board_teaching": "Board teaching", "presentation": "Presentation (slides)",
             "questioning": "Questioning", "group_discussion": "Group discussion",
             "independent_problem_solving": "Independent problem solving", "transition": "Transition"}
ACT_PHASE = {"board_teaching": "lecture", "presentation": "lecture", "questioning": "qa",
             "group_discussion": "discussion", "independent_problem_solving": "individual_work",
             "transition": "transition"}
PHASE_LABEL = {"lecture": "Lecture", "individual_work": "Individual work", "discussion": "Discussion", "qa": "Q&A",
               "transition": "Transition"}


def phase_strip(df_bands, label_col, color_col, title):
    """Teaching phase/activity strip: colour AND a text label inside each band (not colour alone)."""
    st.markdown(f"**{title}**")
    d = pd.DataFrame({"x0": df_bands["start"].astype(float), "x1": df_bands["end"].astype(float),
                      "xm": df_bands["mid"].astype(float), "lab": df_bands[label_col].astype(object),
                      "cat": df_bands[color_col].astype(object), "src": df_bands["source"].astype(object),
                      "row": "Activity"})
    short = {"Presentation (slides)": "Slides", "Board teaching": "Board", "Questioning": "Questions",
             "Group discussion": "Groups", "Independent problem solving": "Solving", "Transition": "Trans.",
             "Lecture": "Lecture", "Individual work": "Individual", "Discussion": "Discussion", "Q&A": "Q&A"}
    d["short"] = d.lab.map(lambda v: short.get(v, v))
    d["wide"] = (d.x1 - d.x0) >= 3
    base = alt.Chart(d).encode(y=alt.Y("row:N", axis=None, title=None,
                                       scale=alt.Scale(paddingInner=0, paddingOuter=0)))
    bars = base.mark_rect(stroke="white", strokeWidth=2, cornerRadius=3).encode(
        x=alt.X("x0:Q", title="Minute of session"), x2="x1:Q",
        color=alt.Color("cat:N", legend=None,
                        scale=alt.Scale(domain=list(PHASE_COLORS), range=list(PHASE_COLORS.values()))),
        tooltip=[alt.Tooltip("lab:N", title="Activity"), alt.Tooltip("x0:Q", title="From minute", format=".1f"),
                 alt.Tooltip("x1:Q", title="To minute", format=".1f"), alt.Tooltip("src:N", title="Source")])
    text = base.mark_text(color="#191919", fontSize=11).encode(
        x=alt.X("xm:Q"), text=alt.Text("short:N"), opacity=alt.condition("datum.wide", alt.value(1), alt.value(0)))
    return alt.layer(bars, text)


with tab_mm:
    st.subheader("Multimodal timeline")
    st.caption("Teaching phase (fused from vision, audio when approved, and instructor-marked events), class-level "
               "acoustic activity and observable classroom behaviour, per minute. Speech activity is not engagement; "
               "posture is not attention.")
    has_audio = "audio_available" in m and (m["audio_available"] == 1).any()
    if not has_audio:
        st.info("Audio is off for this session (default until institutional approval). The phase below is "
                "vision-only plus any instructor-marked events.")
    if "phase_mm" in m and m["phase_mm"].notna().any():
        mb = m[m.phase_mm.notna()].copy()
        mb["start"], mb["end"] = mb.minute, mb.minute + 1
        mb["mid"] = mb.minute + 0.5
        mb["label"] = mb.phase_mm.map(PHASE_LABEL)
        mb["source"] = "inferred (" + mb.modalities_used.fillna("-") + ")"
        # merge runs for readable labels
        runs = []
        for r in mb.itertuples():
            if runs and runs[-1]["phase"] == r.phase_mm and runs[-1]["end"] == r.minute:
                runs[-1]["end"] = r.minute + 1
            else:
                runs.append({"phase": r.phase_mm, "start": r.minute, "end": r.minute + 1, "source": r.source})
        rb = pd.DataFrame(runs)
        rb["mid"] = (rb.start + rb.end) / 2
        rb["label"] = rb.phase.map(PHASE_LABEL)
        st.altair_chart(phase_strip(rb, "label", "phase", "Teaching phase (inferred)"), width="stretch", height=90)
    long = []
    for col, name in (("head_up_pct", "Head raised % (vision)"), ("audio_class_pct", "Class speech % (audio)"),
                      ("audio_instructor_pct", "Instructor speech % (audio)")):
        if col in m and m[col].notna().any():
            long.append(m[["minute", col]].rename(columns={col: "value"}).assign(series=name))
    if long:
        ld = pd.concat(long)
        names_ = list(dict.fromkeys(ld.series))
        st.altair_chart(alt.Chart(ld).mark_line(strokeWidth=2).encode(
            x=alt.X("minute:Q", title="Minute of session"),
            y=alt.Y("value:Q", title="% of minute / of measured students", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("series:N", title=None, scale=alt.Scale(domain=names_, range=SERIES_PALETTE[:len(names_)]),
                            legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("minute:Q", title="Minute"), alt.Tooltip("series:N", title="Series"),
                     alt.Tooltip("value:Q", title="Value", format=".0f")]), width="stretch", height=260)
    if has_audio:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Speech share of lesson", f"{m.audio_speech_pct.mean():.0f}%")
        c2.metric("Turn changes / minute", f"{m.audio_turns.mean():.1f}" if m.audio_turns.notna().any() else "-")
        c3.metric("Overlapping speech", f"{m.audio_overlap_pct.mean():.1f}%" if m.audio_overlap_pct.notna().any() else "-")
        c4.metric("Audio signal quality (SNR)", f"{m.audio_snr_db.median():.0f} dB" if m.audio_snr_db.notna().any() else "-")
    if "modality_disagreement" in m and m.modality_disagreement.notna().any():
        st.markdown("**Vision–audio agreement.** Jensen–Shannon divergence between the two modalities' phase "
                    "probabilities (0 = agree, 1 = completely different). Flagged minutes are where both sensors "
                    "were reliable but disagreed: check them against observer notes.")
        st.altair_chart(alt.Chart(m).mark_bar(color=SERIES).encode(
            x=alt.X("minute:O", title="Minute", axis=alt.Axis(labelOverlap=True)),
            y=alt.Y("modality_disagreement:Q", title="Disagreement (bits)", scale=alt.Scale(domain=[0, 1])),
            tooltip=["minute", alt.Tooltip("modality_disagreement:Q", format=".2f"), "modalities_used",
                     alt.Tooltip("phase_mm_confidence:Q", title="Confidence", format=".2f")]),
            width="stretch", height=170)
    with st.expander("Table view"):
        cols = [c for c in ("minute", "phase_mm", "phase_mm_confidence", "modalities_used", "modality_disagreement",
                            "audio_speech_pct", "audio_instructor_pct", "audio_class_pct", "audio_overlap_pct",
                            "audio_turns", "audio_snr_db", "head_up_pct") if c in m]
        st.dataframe(m[cols], hide_index=True, width="stretch")

with tab_strategy:
    st.subheader("Teaching Strategy Analytics")
    st.caption("How observable class-level behaviour changes around teaching activities and events. These are "
               "associations in time, not causes, and they do not measure attention, engagement or learning. Use "
               "independent observer annotations as the reference wherever possible.")
    segs = load_table(str(db_path), "activity_segments", sid)
    resp_s = load_table(str(db_path), "strategy_responses", sid)
    curves = load_table(str(db_path), "response_curves", sid)
    comps = load_table(str(db_path), "activity_comparisons", sid)
    if segs.empty and resp_s.empty:
        st.info("No teaching-strategy results for this session. They need `teacher.consent: true` (the "
                "instructor's teaching is what is analysed) and, ideally, `strategy.annotations_csv` with "
                "independent observer annotations. Try `python process_video.py --demo-multimodal`.")
    else:
        if not segs.empty:
            sb = segs.assign(start=segs.start_s / 60, end=segs.end_s / 60)
            sb["mid"] = (sb.start + sb.end) / 2
            sb["label"] = sb.activity.map(ACT_LABEL)
            sb["phase"] = sb.activity.map(ACT_PHASE)
            st.altair_chart(phase_strip(sb, "label", "phase",
                                        f"Teaching activities ({segs.source.iloc[0]})"), width="stretch", height=90)
            if (segs.source == "inferred").any():
                st.warning("Activities were INFERRED from the same class signals they are compared with. Treat "
                           "the results as exploratory; add independent annotations for conclusions.")
        if not resp_s.empty:
            st.markdown("#### Event-aligned responses")
            ev_types = sorted(resp_s.event_type.unique())
            c1, c2, c3 = st.columns(3)
            et = c1.selectbox("Event", ev_types)
            inds = sorted(resp_s[resp_s.event_type == et].indicator.unique())
            ind = c2.selectbox("Indicator", inds, index=inds.index("head_up") if "head_up" in inds else 0)
            zones_ = sorted(resp_s[(resp_s.event_type == et) & (resp_s.indicator == ind)].zone.unique())
            zsel = c3.multiselect("Groups", zones_, default=["class"] if "class" in zones_ else zones_[:1])
            cv = curves[(curves.event_type == et) & (curves.indicator == ind) & (curves.zone.isin(zsel))]
            if not cv.empty:
                unit = "shoulder-widths/s" if ind == "movement" else "percentage points"
                zdom = list(dict.fromkeys(zsel))
                band = alt.Chart(cv).mark_area(opacity=0.15).encode(
                    x=alt.X("offset_s:Q", title="Seconds from event"),
                    y=alt.Y("ci_low:Q", title=f"Change from the 30 s before ({unit})"), y2="ci_high:Q",
                    color=alt.Color("zone:N", scale=alt.Scale(domain=zdom, range=SERIES_PALETTE[:len(zdom)]), legend=None))
                ln = alt.Chart(cv).mark_line(strokeWidth=2).encode(
                    x="offset_s:Q", y="mean:Q",
                    color=alt.Color("zone:N", title="Group", scale=alt.Scale(domain=zdom, range=SERIES_PALETTE[:len(zdom)]),
                                    legend=alt.Legend(orient="top")),
                    tooltip=[alt.Tooltip("offset_s:Q", title="Seconds"), alt.Tooltip("zone:N", title="Group"),
                             alt.Tooltip("mean:Q", title="Mean change", format="+.1f"),
                             alt.Tooltip("ci_low:Q", title="95% low", format="+.1f"),
                             alt.Tooltip("ci_high:Q", title="95% high", format="+.1f"),
                             alt.Tooltip("n_events:Q", title="Events")])
                rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 3], color="#191919").encode(x="x:Q")
                zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#9c9c9c").encode(y="y:Q")
                st.altair_chart(alt.layer(band, ln, rule, zero), width="stretch", height=280)
            sel = resp_s[(resp_s.event_type == et) & (resp_s.indicator == ind)]
            show = sel[["zone", "n_events", "delta", "ci_low", "ci_high", "latency_s", "magnitude", "duration_s",
                        "recovery_s", "excess", "matched_p", "source"]].rename(columns={
                "zone": "Group", "n_events": "Events", "delta": "Change", "ci_low": "95% low", "ci_high": "95% high",
                "latency_s": "Latency (s)", "magnitude": "Peak", "duration_s": "Duration (s)",
                "recovery_s": "Recovery (s)", "excess": "vs matched baseline", "matched_p": "p (matched)",
                "source": "Activities from"})
            st.dataframe(show.round(2), hide_index=True, width="stretch")
            if (sel.n_events < 8).any():
                st.caption("Fewer than 8 events: descriptive only. Pool lectures with `analyze_strategies.py`.")
            with st.expander("How these are calculated"):
                st.markdown("- **Change**: mean in [5 s, 35 s) after each event minus the 30 s before, averaged over "
                            "events; 95% interval treats overlapping events as one cluster.\n"
                            "- **Latency / peak / duration / recovery**: from the mean curve, against a noise band of "
                            "±2 SD (autocorrelation-adjusted); shown only when the change differs from the matched "
                            "baseline (p < 0.05), otherwise empty = no detectable response.\n"
                            "- **vs matched baseline**: the same calculation at random times inside the same teaching "
                            "activity without the event; p = how often such pseudo-events give a change this large.\n"
                            "- Groups (front/middle/back) are shown only where each zone had enough measured students.")
        if not comps.empty:
            st.markdown("#### Between teaching activities")
            ci_ = comps.copy()
            ci_["pair"] = ci_.activity_a.map(ACT_LABEL) + " − " + ci_.activity_b.map(ACT_LABEL)
            indc = st.selectbox("Indicator ", sorted(ci_.indicator.unique()))
            cc = ci_[ci_.indicator == indc]
            st.altair_chart(alt.layer(
                alt.Chart(cc).mark_rule(color=SERIES, strokeWidth=2).encode(
                    y=alt.Y("pair:N", title=None, sort=None, axis=alt.Axis(labelLimit=420)),
                    x=alt.X("ci_low:Q", title="Difference (A − B), 95% interval"),
                    x2="ci_high:Q"),
                alt.Chart(cc).mark_point(color=SERIES, filled=True, size=70).encode(
                    y=alt.Y("pair:N", sort=None), x="diff:Q",
                    tooltip=[alt.Tooltip("pair:N", title="A − B"), alt.Tooltip("diff:Q", format="+.1f"),
                             alt.Tooltip("ci_low:Q", format="+.1f"), alt.Tooltip("ci_high:Q", format="+.1f"),
                             alt.Tooltip("n_a:Q", title="Minutes A"), alt.Tooltip("n_b:Q", title="Minutes B")]),
                alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#9c9c9c").encode(x="x:Q")
            ), width="stretch", height=max(140, 34 * len(cc)))
        st.markdown("#### Across lectures")
        st.caption("Single lectures are noisy. `python analyze_strategies.py --polls polls.csv` pools lectures "
                   "(random effects, heterogeneity I²) and relates class-level poll/quiz results to lecture "
                   "indicators (exploratory correlation).")
        lp = ROOT / "outputs" / "strategy_longitudinal.json"
        if lp.exists():
            import json as _json
            lg = _json.loads(lp.read_text())
            pdf = pd.DataFrame(lg.get("pooled", []))
            if not pdf.empty:
                st.dataframe(pdf, hide_index=True, width="stretch")
        rep = ROOT / "outputs" / "reports" / f"session_{sid}.html"
        if rep.exists():
            st.download_button("Download post-lecture report (HTML)", rep.read_bytes(), file_name=rep.name,
                               mime="text/html")
        else:
            st.caption(f"Post-lecture report: `python report_lecture.py --session {sid}`")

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
