"""Local SQLite storage. Only sessions and class/zone/cell-level aggregates.

There is deliberately no table for individual people, keypoints or images.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL,
    source_kind TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    model TEXT,
    device TEXT,
    settings_json TEXT,
    end_reason TEXT
);
CREATE TABLE IF NOT EXISTS minutes (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    minute INTEGER NOT NULL,
    PRIMARY KEY (session_id, minute)
);
CREATE TABLE IF NOT EXISTS zone_minutes (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    minute INTEGER NOT NULL,
    zone TEXT NOT NULL,
    people_mean REAL, behaviour_people REAL, min_indicator_n REAL, insufficient INTEGER,
    facing_front_pct REAL, head_up_pct REAL, looking_down_pct REAL, upright_pct REAL,
    hand_raises INTEGER, movement REAL,
    PRIMARY KEY (session_id, minute, zone)
);
CREATE TABLE IF NOT EXISTS response_events (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    event_type TEXT, indicator TEXT, n_events INTEGER,
    delta REAL, ci_low REAL, ci_high REAL, p_value REAL, peak_latency_s REAL
);
CREATE TABLE IF NOT EXISTS change_points (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    indicator TEXT, t_s REAL, mean_before REAL, mean_after REAL, delta REAL, strength REAL
);
CREATE TABLE IF NOT EXISTS spatial_windows (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    window_start_s REAL, n_cells INTEGER, gini_head_up REAL, gini_hands REAL, front_back_gradient REAL
);
CREATE TABLE IF NOT EXISTS spatial_cells (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    window_start_s REAL, row INTEGER, col INTEGER,
    people_mean REAL, head_up_pct REAL, hand_rate REAL, movement REAL
);
CREATE TABLE IF NOT EXISTS activity_segments (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    start_s REAL, end_s REAL, activity TEXT, source TEXT
);
CREATE TABLE IF NOT EXISTS strategy_responses (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    event_type TEXT, indicator TEXT, zone TEXT, source TEXT, context_activity TEXT,
    n_events INTEGER, n_blocks INTEGER, delta REAL, ci_low REAL, ci_high REAL,
    latency_s REAL, magnitude REAL, duration_s REAL, recovery_s REAL,
    matched_null REAL, excess REAL, matched_p REAL, autocorr REAL, detected INTEGER
);
CREATE TABLE IF NOT EXISTS response_curves (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    event_type TEXT, indicator TEXT, zone TEXT, offset_s REAL, mean REAL, ci_low REAL, ci_high REAL,
    n_events INTEGER
);
CREATE TABLE IF NOT EXISTS activity_comparisons (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    indicator TEXT, activity_a TEXT, activity_b TEXT, n_a INTEGER, n_b INTEGER,
    diff REAL, ci_low REAL, ci_high REAL
);
CREATE TABLE IF NOT EXISTS event_log (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    t_s REAL, event_type TEXT, source TEXT
);
"""

# Every per-minute column, in order. Added with ALTER TABLE if an older database lacks them.
MINUTE_COLS: Dict[str, str] = {
    # coverage and quality
    "n_frames": "INTEGER", "people_mean": "REAL", "people_max": "INTEGER", "coverage_pct": "REAL",
    "kpt_conf_mean": "REAL", "missing_kpt_pct": "REAL", "upright_measurable_pct": "REAL", "insufficient": "INTEGER",
    "behaviour_people": "REAL",  # people whose behaviour is measured (not accessibility-excluded)
    "min_indicator_n": "REAL",   # fewest measured contributors behind any published indicator (>= k)
    # core indicators (+ F8 uncertainty)
    "facing_front_pct": "REAL", "facing_front_ci_low": "REAL", "facing_front_ci_high": "REAL",
    "head_up_pct": "REAL", "head_up_ci_low": "REAL", "head_up_ci_high": "REAL",
    "looking_down_pct": "REAL", "looking_down_ci_low": "REAL", "looking_down_ci_high": "REAL",
    "upright_pct": "REAL", "hand_raises": "INTEGER", "movement": "REAL",
    "sync_peak": "REAL", "sync_events": "INTEGER",
    "uncertain": "INTEGER", "unknown_pct": "REAL", "excluded_pct": "REAL",
    # F1 context
    "phase": "TEXT", "phase_source": "TEXT", "phase_confidence": "REAL", "phase_consistent_pct": "REAL",
    # F2 occlusion / fusion
    "occlusion_pct": "REAL", "multi_view_pct": "REAL", "cameras": "INTEGER", "camera_dropout_s": "REAL",
    # live speed and reliability (class test plan, section 4): numbers only
    "camera_reconnects": "INTEGER", "frames_skipped": "INTEGER", "live_delay_s_max": "REAL",
    "live_delay_s_p95": "REAL", "people_best_camera": "REAL",
    # F3 synchrony
    "sync_head_q": "REAL", "sync_motion_q": "REAL", "collective_transitions": "INTEGER", "sync_lag_back_s": "REAL",
    # F4 teacher
    "teacher_present_pct": "REAL", "teacher_moving_pct": "REAL", "teacher_events": "INTEGER",
    "teacher_gesture_events": "INTEGER",
    # F5 actions
    "act_hand_raise": "INTEGER", "act_stretch": "INTEGER", "act_stand_up": "INTEGER",
    "act_writing": "INTEGER", "act_turn_to_peer": "INTEGER", "writing_pct": "REAL",
    # F6 adaptive baseline
    "head_up_threshold": "REAL", "z_head_up": "REAL", "z_facing_front": "REAL", "z_movement": "REAL",
    # F9 sampling / resolution
    "fps": "REAL", "sample_fps_avg": "REAL", "scale_avg": "REAL", "tiling_pct": "REAL",
    "latency_ms_mean": "REAL", "latency_ms_p95": "REAL", "cpu_pct": "REAL", "mem_mb": "REAL", "gpu_pct": "REAL",
    # F10 online change alerts (+1 up, -1 down, 0 none)
    "cusum_head_up": "INTEGER", "cusum_facing_front": "INTEGER", "cusum_movement": "INTEGER",
    # Multimodal: audio activity (optional; class-level, no audio stored)
    "audio_available": "INTEGER", "audio_channels": "TEXT", "audio_speech_pct": "REAL", "audio_silence_pct": "REAL",
    "audio_instructor_pct": "REAL", "audio_class_pct": "REAL", "audio_overlap_pct": "REAL",
    "audio_speech_silence_ratio": "REAL", "audio_turns": "INTEGER", "audio_turn_mean_s": "REAL",
    "audio_class_turn_mean_s": "REAL", "audio_rel_activity_db": "REAL", "audio_snr_db": "REAL",
    "audio_clipping_pct": "REAL",
    # Multimodal phase fusion
    "phase_mm": "TEXT", "phase_mm_confidence": "REAL", "phase_mm_entropy": "REAL",
    "modality_disagreement": "REAL", "modality_conflict": "INTEGER", "modalities_used": "TEXT",
    # F8 interval provenance
    "ci_method": "TEXT", "id_fragmentation": "REAL",
}
ZONE_COLS = ["people_mean", "behaviour_people", "min_indicator_n", "insufficient", "facing_front_pct", "head_up_pct", "looking_down_pct",
             "upright_pct", "hand_raises", "movement"]


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.execute("PRAGMA foreign_keys = ON")
    # Deleted rows are overwritten with zeros instead of lingering in free pages,
    # and no -wal/-shm side files keep old pages around (review issue 8).
    con.execute("PRAGMA secure_delete = ON")
    con.execute("PRAGMA journal_mode = DELETE")
    con.executescript(SCHEMA)
    have = {r[1] for r in con.execute("PRAGMA table_info(minutes)")}
    for col, typ in MINUTE_COLS.items():
        if col not in have:
            con.execute(f"ALTER TABLE minutes ADD COLUMN {col} {typ}")
    if "end_reason" not in {r[1] for r in con.execute("PRAGMA table_info(sessions)")}:
        con.execute("ALTER TABLE sessions ADD COLUMN end_reason TEXT")
    sr = {r[1] for r in con.execute("PRAGMA table_info(strategy_responses)")}
    if sr and "detected" not in sr:
        con.execute("ALTER TABLE strategy_responses ADD COLUMN detected INTEGER")
    zc = {r[1] for r in con.execute("PRAGMA table_info(zone_minutes)")}
    if "behaviour_people" not in zc:
        con.execute("ALTER TABLE zone_minutes ADD COLUMN behaviour_people REAL")
    if "min_indicator_n" not in zc:
        con.execute("ALTER TABLE zone_minutes ADD COLUMN min_indicator_n REAL")
    con.commit()
    return con


def start_session(con, label: str, source_kind: str, model: str, device: str, settings: Dict) -> int:
    cur = con.execute(
        "INSERT INTO sessions (label, source_kind, started_at, model, device, settings_json) VALUES (?,?,?,?,?,?)",
        (label, source_kind, time.time(), model, device, json.dumps(settings, default=str)),
    )
    con.commit()
    return int(cur.lastrowid)


def save_minute(con, session_id: int, minute: int, data: Dict) -> None:
    c = data["class"]
    cols = list(MINUTE_COLS)
    con.execute(
        f"INSERT OR REPLACE INTO minutes (session_id, minute, {', '.join(cols)}) "
        f"VALUES (?, ?, {', '.join('?' * len(cols))})",
        [session_id, minute] + [c.get(k) for k in cols],
    )
    for zone, z in data.get("zones", {}).items():
        con.execute(
            f"INSERT OR REPLACE INTO zone_minutes (session_id, minute, zone, {', '.join(ZONE_COLS)}) "
            f"VALUES (?, ?, ?, {', '.join('?' * len(ZONE_COLS))})",
            [session_id, minute, zone] + [z.get(k) for k in ZONE_COLS],
        )
    con.commit()


def save_rows(con, table: str, session_id: int, rows: List[Dict]) -> None:
    for r in rows:
        keys = [k for k in r if k != "cells"]
        con.execute(f"INSERT INTO {table} (session_id, {', '.join(keys)}) VALUES (?, {', '.join('?' * len(keys))})",
                    [session_id] + [r[k] for k in keys])
    con.commit()


END_REASONS = ("completed", "stopped_by_user", "stopped_by_system", "camera_lost", "network_violation")  # or "error: <Type>"


def end_session(con, session_id: int, reason: Optional[str] = None) -> None:
    """Mark the session finished and say how it ended (a session with no end time was cut off:
    the computer lost power or the process was killed)."""
    con.execute("UPDATE sessions SET ended_at=?, end_reason=? WHERE id=?", (time.time(), reason, session_id))
    con.commit()


def _compact(con) -> None:
    """Overwrite and drop freed pages so deleted values do not survive in the file."""
    con.commit()
    con.execute("VACUUM")


def delete_session(con, session_id: int) -> None:
    """Delete a session and every row that belongs to it (all tables cascade)."""
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("DELETE FROM sessions WHERE id=?", (int(session_id),))
    _compact(con)


def delete_profile(con, context_key: str) -> int:
    """Delete a course baseline profile (it pools several sessions, see docs/privacy.md)."""
    try:
        cur = con.execute("DELETE FROM baseline_contrib WHERE context_key=?", (context_key,))
    except sqlite3.OperationalError:
        return 0
    _compact(con)
    return cur.rowcount


def purge_older_than(con, days: Optional[float]) -> int:
    """Retention policy: delete sessions older than `days` (their course-profile contributions cascade)."""
    if not days:
        return 0
    cutoff = time.time() - days * 86400
    con.execute("PRAGMA foreign_keys = ON")
    cur = con.execute("DELETE FROM sessions WHERE started_at < ?", (cutoff,))
    n = cur.rowcount
    n_prof = 0  # course-profile contributions are per session and cascade with it
    if n or n_prof:
        _compact(con)
    return n
