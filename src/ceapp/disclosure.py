"""Statistical disclosure control: one place that decides what may be stored.

Every behavioural number written to the database passes through this module.

Rules (k = privacy.min_group_size, default 5):

R1  Primary suppression. A behavioural value describing a group of fewer than
    k people is not stored (NULL). This applies to the class, each zone, each
    spatial cell, and the subset used for posture (students not in an
    accessibility-excluded area).
R2  Complementary suppression (no recovery by subtraction). When a total is
    published together with its parts (class = front + middle + back zones;
    zone = its spatial cells), the suppressed parts taken together must hold
    either nobody or at least k people. Otherwise more parts (smallest first)
    are suppressed until that holds.
R3  Nested partitions. Spatial cells are always sub-divisions of the zones
    (their rows ARE the zones), so no two published groupings can be
    differenced into a thin strip of seats.
R4  Time aggregation. A value aggregated over several minutes (a spatial
    window) is stored only if the group met k in EVERY minute of the window,
    so a suppressed minute cannot be recovered as window total minus the
    published minutes.
R5  Sensitive small counts. The number of people in an accessibility-excluded
    area is stored only when at least k people are excluded AND at least k are
    not (otherwise it reveals who uses accessible seating).
R6  Individuals. The teacher is one identifiable person. Teacher behaviour
    (presence, movement, gesture times) is analysed and stored only with
    teacher.consent: true. Without consent the teacher is only removed from
    the student counts. External event logs (e.g. slide changes) are
    instructor-provided and stored.

audit_database() re-checks a whole database against R1, R2 and R5 and is
used by tests, the dashboard export and `audit_privacy.py`.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

# Every per-minute column is in exactly one category (tests/test_disclosure.py checks
# this against storage.MINUTE_COLS, so a new column cannot be added unclassified).
# Rule: when fewer than k people are measured, ONLY the always-published columns are kept.
ALWAYS_PUBLISHED = {
    # presence counts and run metadata: not behaviour (see docs/privacy.md, residual risks)
    "n_frames", "people_mean", "people_max", "coverage_pct", "insufficient", "cameras", "camera_dropout_s",
    "camera_reconnects", "frames_skipped", "people_best_camera",
    "audio_available", "audio_channels",
    # computer load: driven by the hardware and model, not by what people do
    "fps", "latency_ms_mean", "latency_ms_p95", "cpu_pct", "mem_mb", "gpu_pct",
    "live_delay_s_max", "live_delay_s_p95",
    # instructor-provided phase (a schedule-given phase is kept; an inferred one is behaviour)
    "phase", "phase_source", "phase_confidence",
}
BEHAVIOUR_MINUTE_COLS = [
    "facing_front_pct", "facing_front_ci_low", "facing_front_ci_high",
    "head_up_pct", "head_up_ci_low", "head_up_ci_high",
    "looking_down_pct", "looking_down_ci_low", "looking_down_ci_high",
    "upright_pct", "hand_raises", "movement", "sync_peak", "sync_events",
    "phase_consistent_pct", "sync_head_q", "sync_motion_q", "collective_transitions", "sync_lag_back_s",
    "act_hand_raise", "act_stretch", "act_stand_up", "act_writing", "act_turn_to_peer", "writing_pct",
    "z_head_up", "z_facing_front", "z_movement", "cusum_head_up", "cusum_facing_front", "cusum_movement",
]
# Not behaviour by name, but computed from the measured people's poses, so they can
# reveal something about a small group (e.g. a 1-person zone's personal head threshold,
# or sampling rate that rises when people move).
BEHAVIOUR_DERIVED_COLS = [
    "head_up_threshold", "sample_fps_avg", "scale_avg", "tiling_pct",
    "kpt_conf_mean", "missing_kpt_pct", "upright_measurable_pct", "uncertain", "unknown_pct",
    "occlusion_pct", "multi_view_pct", "ci_method", "id_fragmentation",
    # audio activity of the room (class-level) and multimodal phase inference
    "audio_speech_pct", "audio_silence_pct", "audio_instructor_pct", "audio_class_pct", "audio_overlap_pct",
    "audio_speech_silence_ratio", "audio_turns", "audio_turn_mean_s", "audio_class_turn_mean_s",
    "audio_rel_activity_db", "audio_snr_db", "audio_clipping_pct",
    "phase_mm", "phase_mm_confidence", "phase_mm_entropy", "modality_disagreement", "modality_conflict",
    "modalities_used",
]
# Stored only under their own rule (R5): accessibility-excluded share and the measured count.
SPECIAL_COLS = {"excluded_pct", "behaviour_people", "min_indicator_n"}
INFERRED_PHASE_COLS = ["phase", "phase_source", "phase_confidence"]
# Teacher = one person: only with consent (R6).
TEACHER_MINUTE_COLS = ["teacher_present_pct", "teacher_moving_pct", "teacher_events", "teacher_gesture_events"]
ZONE_BEHAVIOUR_COLS = ["facing_front_pct", "head_up_pct", "looking_down_pct", "upright_pct", "hand_raises", "movement"]
CELL_BEHAVIOUR_COLS = ["head_up_pct", "hand_rate", "movement"]
PCT_COLS_ROUND = 0          # shares stored as whole percentages (limits differencing across minutes)
PEOPLE_ROUND = 1            # mean head counts to 0.1


def _small_gap(total: float, part: Optional[float], k: int) -> bool:
    """True if total - part reveals a group of 1..k-1 people (R5)."""
    if part is None:
        return False
    gap = (total or 0.0) - part
    return 0.05 < gap and (gap < k - 1e-6 or part < k - 1e-6)


def coarsen(row: Dict) -> Dict:
    """Round stored shares and counts (residual-risk reduction for differencing across minutes)."""
    for key, v in list(row.items()):
        if v is None or isinstance(v, str):
            continue
        if key.endswith("_pct") or key.endswith("_ci_low") or key.endswith("_ci_high"):
            row[key] = round(float(v), PCT_COLS_ROUND)
        elif key in ("people_mean", "behaviour_people"):
            row[key] = round(float(v), PEOPLE_ROUND)
    return row


def suppress_minute(c: Dict, k: int, behaviour_people: float, excluded_people: Optional[float],
                    teacher_consent: bool) -> Dict:
    """Apply R1, R5 and R6 to one class-level minute row (in place). Returns it.

    behaviour_people: mean number of people per frame whose behaviour is measured
    (visible and not in an accessibility-excluded area).
    """
    people = c.get("people_mean") or 0.0
    c["behaviour_people"] = round(behaviour_people, 2)
    if behaviour_people < k:
        c["insufficient"] = 1
        for col in list(c):
            if col not in ALWAYS_PUBLISHED and col not in SPECIAL_COLS and not col.startswith("_"):
                c[col] = None
        for col in BEHAVIOUR_MINUTE_COLS + BEHAVIOUR_DERIVED_COLS:
            c[col] = None
        if c.get("phase_source") == "inferred":
            for col in INFERRED_PHASE_COLS:
                c[col] = None
    ex = excluded_people or 0.0
    if not (ex >= k and people - ex >= k):
        c["excluded_pct"] = None
    # people_mean - behaviour_people is the number in the excluded area: store the
    # measured count only when that difference is 0 or itself >= k (R5).
    if _small_gap(people, c["behaviour_people"], k):
        c["behaviour_people"] = None
    if not teacher_consent:
        for col in TEACHER_MINUTE_COLS:
            c[col] = None
    return c


def complementary(parts: Dict[str, float], suppressed: Iterable[str], k: int) -> List[str]:
    """R2. parts: name -> people. Returns the full list of parts to suppress.

    The suppressed parts together must contain 0 or >= k people; otherwise the
    smallest published parts are added until that holds (or everything is
    suppressed).
    """
    supp = set(suppressed)
    while True:
        hidden = sum(parts[p] for p in supp)
        if hidden == 0 or hidden >= k:
            return sorted(supp)
        rest = sorted((v, n) for n, v in parts.items() if n not in supp)
        if not rest:
            return sorted(supp)
        supp.add(rest[0][1])


def suppress_zones(class_row: Dict, zones: Dict[str, Dict], k: int) -> Dict[str, Dict]:
    """R1 + R2 for the zone rows of one minute (in place)."""
    if class_row.get("insufficient"):
        targets = list(zones)            # nothing behavioural published for this minute
    else:
        size = {z: r.get("behaviour_people", r.get("people_mean")) or 0.0 for z, r in zones.items()}
        primary = [z for z, n in size.items() if n < k]
        targets = complementary(size, primary, k)
    for z in targets:
        zones[z]["insufficient"] = 1
        for col in ZONE_BEHAVIOUR_COLS:
            zones[z][col] = None
    for z, r in zones.items():
        if _small_gap(r.get("people_mean") or 0.0, r.get("behaviour_people"), k):
            r["behaviour_people"] = None
        coarsen(r)
    return zones


def published_zones(zones: Dict[str, Dict]) -> set:
    return {z for z, r in zones.items() if not r.get("insufficient")}


def audit_database(con, k: int) -> List[str]:
    """Scan a database for values that break R1, R2, R5 or R6. Returns readable violations.

    Not checkable from stored data (enforced at write time and covered by tests
    instead): R4 for spatial windows (per-minute cell sizes are not stored) and
    the use of only published minutes in change points and response summaries.
    """
    v: List[str] = []
    q = lambda sql, *a: con.execute(sql, a).fetchall()
    cols = {r[1] for r in q("PRAGMA table_info(minutes)")}
    zcols = {r[1] for r in q("PRAGMA table_info(zone_minutes)")}
    size = "COALESCE(behaviour_people, people_mean, 0)" if "behaviour_people" in cols else "COALESCE(people_mean, 0)"
    zsize = size if "behaviour_people" in zcols else "COALESCE(people_mean, 0)"
    hidden_cols = [c for c in BEHAVIOUR_MINUTE_COLS + BEHAVIOUR_DERIVED_COLS if c in cols]
    if hidden_cols:
        cond = " OR ".join(f"{c} IS NOT NULL" for c in hidden_cols)
        for sid, m, pm, ins in q(f"SELECT session_id, minute, {size}, insufficient FROM minutes "
                                 f"WHERE ({size} < ? OR insufficient = 1) AND ({cond})", k):
            v.append(f"minutes s{sid} m{m}: behaviour stored with {pm} people (< {k}) or for a suppressed minute")
    for table, cl in (("minutes", cols), ("zone_minutes", zcols)):
        if "min_indicator_n" in cl:
            for row in q(f"SELECT session_id, minute, min_indicator_n FROM {table} "
                         "WHERE min_indicator_n IS NOT NULL AND min_indicator_n < ?", k - 1e-9):
                v.append(f"{table} s{row[0]} m{row[1]}: an indicator was computed from {row[2]} measured students")
    if "excluded_pct" in cols:
        for sid, m, pm, ex in q("SELECT session_id, minute, people_mean, excluded_pct FROM minutes WHERE excluded_pct IS NOT NULL"):
            n_ex = (pm or 0) * ex / 100.0
            if n_ex < k - 0.5 or (pm or 0) - n_ex < k - 0.5:
                v.append(f"minutes s{sid} m{m}: excluded share stored for a group under {k}")
    for table, cl in (("minutes", cols), ("zone_minutes", zcols)):
        if "behaviour_people" in cl:
            for row in q(f"SELECT session_id, minute, people_mean, behaviour_people FROM {table} "
                         "WHERE behaviour_people IS NOT NULL"):
                if _small_gap(row[2] or 0.0, row[3], k):
                    v.append(f"{table} s{row[0]} m{row[1]}: people_mean - behaviour_people reveals "
                             f"{(row[2] or 0) - row[3]:.1f} excluded people")
    if "teacher_moving_pct" in cols:
        # Review R1-04: consent is checked per session (each session's own settings), so a
        # consented session next to a non-consented one is judged correctly.
        tcols = [c for c in TEACHER_MINUTE_COLS if c in cols]
        tcond = " OR ".join(f"m.{c} IS NOT NULL" for c in tcols)
        for sid, n in q(f"SELECT m.session_id, COUNT(*) FROM minutes m JOIN sessions s ON s.id = m.session_id "
                        f"WHERE ({tcond}) AND COALESCE(s.settings_json, '') NOT LIKE ? GROUP BY m.session_id",
                        '%"teacher_consent": true%'):
            v.append(f"session {sid}: teacher data stored in {n} minute(s) without teacher.consent")
    zcond = " OR ".join(f"{c} IS NOT NULL" for c in ZONE_BEHAVIOUR_COLS)
    for sid, m, z, pm in q(f"SELECT session_id, minute, zone, {zsize} FROM zone_minutes "
                           f"WHERE {zsize} < ? AND ({zcond})", k):
        v.append(f"zone s{sid} m{m} {z}: behaviour stored with {pm} people")
    # R2: suppressed zones of a published minute must hold 0 or >= k people together
    rows = q(f"SELECT z.session_id, z.minute, z.zone, {zsize.replace('behaviour_people', 'z.behaviour_people').replace('people_mean', 'z.people_mean')}, "
             "z.head_up_pct IS NULL AND z.hand_raises IS NULL, m.insufficient FROM zone_minutes z "
             "JOIN minutes m ON m.session_id=z.session_id AND m.minute=z.minute")
    groups: Dict[tuple, List] = {}
    for sid, m, z, n, supp, ins in rows:
        groups.setdefault((sid, m, ins), []).append((z, n or 0.0, bool(supp)))
    for (sid, m, ins), parts in groups.items():
        if ins:
            if any(not sp for _, _, sp in parts):
                v.append(f"zones s{sid} m{m}: zone behaviour stored for a suppressed minute")
            continue
        hidden = sum(n for _, n, sp in parts if sp)
        if 0 < hidden < k:
            v.append(f"zones s{sid} m{m}: suppressed zones hold {hidden:.1f} people, recoverable by subtraction")
        if "sync_lag_back_s" in cols:
            pub = {z for z, _, sp in parts if not sp}
            lag = q("SELECT sync_lag_back_s FROM minutes WHERE session_id=? AND minute=?", sid, m)
            if lag and lag[0][0] is not None and not {"front", "back"} <= pub:
                v.append(f"minutes s{sid} m{m}: front-back lag stored although a zone is suppressed")
    ccond = " OR ".join(f"{c} IS NOT NULL" for c in CELL_BEHAVIOUR_COLS)
    for sid, w, r, c_, pm in q(f"SELECT session_id, window_start_s, row, col, people_mean FROM spatial_cells "
                               f"WHERE COALESCE(people_mean,0) < ? AND ({ccond})", k):
        v.append(f"cell s{sid} w{w} ({r},{c_}): stored with {pm} people")
    try:
        for (n,) in q("SELECT COUNT(*) FROM event_log WHERE source='skeleton'"):
            if n:
                v.append(f"event_log: {n} teacher skeleton events stored")
    except Exception:
        pass
    try:
        for (n,) in q("SELECT COUNT(*) FROM response_events WHERE n_events < 8"):
            if n:
                v.append(f"response_events: {n} summaries from fewer than 8 events")
    except Exception:
        pass
    return v


def sanitize_database(con, k: int) -> int:
    """Re-apply R1, R2 and R5 to rows already stored (e.g. by an older version).

    Idempotent. Returns how many violations were found before fixing.
    """
    found = len(audit_database(con, k))
    if not found:
        return 0
    cols = {r[1] for r in con.execute("PRAGMA table_info(minutes)")}
    beh = [c for c in BEHAVIOUR_MINUTE_COLS + BEHAVIOUR_DERIVED_COLS if c in cols]
    for table in ("minutes", "zone_minutes"):
        if "behaviour_people" not in {r[1] for r in con.execute(f"PRAGMA table_info({table})")}:
            con.execute(f"ALTER TABLE {table} ADD COLUMN behaviour_people REAL")
    for table in ("minutes", "zone_minutes"):
        for rid, pm, bp in con.execute(f"SELECT rowid, people_mean, behaviour_people FROM {table} "
                                       "WHERE behaviour_people IS NOT NULL").fetchall():
            if _small_gap(pm or 0.0, bp, k):
                con.execute(f"UPDATE {table} SET behaviour_people=NULL WHERE rowid=?", (rid,))
    size = "COALESCE(behaviour_people, people_mean, 0)"
    con.execute(f"UPDATE minutes SET insufficient=1 WHERE {size} < ?", (k,))
    con.execute(f"UPDATE minutes SET {', '.join(c + '=NULL' for c in beh)} WHERE insufficient=1")
    if "teacher_moving_pct" in cols:
        con.execute("UPDATE minutes SET teacher_present_pct=NULL, teacher_moving_pct=NULL, teacher_events=NULL, "
                    "teacher_gesture_events=NULL "
                    "WHERE session_id IN (SELECT id FROM sessions WHERE COALESCE(settings_json, '') NOT LIKE ?)",
                    ('%"teacher_consent": true%',))
    if "excluded_pct" in cols:
        con.execute("UPDATE minutes SET excluded_pct=NULL WHERE excluded_pct IS NOT NULL AND "
                    "(COALESCE(people_mean,0)*excluded_pct/100.0 < ? OR "
                    " COALESCE(people_mean,0)*(1-excluded_pct/100.0) < ?)", (k - 1e-6, k - 1e-6))
    zset = ", ".join(c + "=NULL" for c in ZONE_BEHAVIOUR_COLS)
    con.execute(f"UPDATE zone_minutes SET insufficient=1, {zset} WHERE {size} < ?", (k,))
    con.execute(f"UPDATE zone_minutes SET insufficient=1, {zset} WHERE EXISTS (SELECT 1 FROM minutes m WHERE "
                f"m.session_id=zone_minutes.session_id AND m.minute=zone_minutes.minute AND m.insufficient=1)")
    # R2 on zones, minute by minute
    rows = con.execute(f"SELECT session_id, minute, zone, {size}, head_up_pct IS NULL AND hand_raises IS NULL "
                       "FROM zone_minutes").fetchall()
    by: Dict[tuple, Dict] = {}
    for sid, m, z, n, supp in rows:
        by.setdefault((sid, m), {})[z] = (n, supp)
    for (sid, m), parts in by.items():
        targets = complementary({z: n for z, (n, _) in parts.items()}, [z for z, (_, sp) in parts.items() if sp], k)
        for z in targets:
            con.execute(f"UPDATE zone_minutes SET insufficient=1, {zset} WHERE session_id=? AND minute=? AND zone=?",
                        (sid, m, z))
    if "sync_lag_back_s" in cols:
        con.execute("UPDATE minutes SET sync_lag_back_s=NULL WHERE EXISTS (SELECT 1 FROM zone_minutes z WHERE "
                    "z.session_id=minutes.session_id AND z.minute=minutes.minute AND z.zone IN ('front','back') "
                    "AND z.head_up_pct IS NULL AND z.hand_raises IS NULL)")
    con.execute(f"DELETE FROM spatial_cells WHERE COALESCE(people_mean,0) < ?", (k,))
    con.execute("DELETE FROM response_events WHERE n_events < 8")
    try:
        con.execute("DELETE FROM event_log WHERE source='skeleton'")
    except Exception:
        pass
    con.commit()
    return found
