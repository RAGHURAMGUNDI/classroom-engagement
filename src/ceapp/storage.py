"""Local SQLite storage. Only sessions and per-minute class/zone aggregates.

There is deliberately no table for individual people, keypoints or images.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Dict, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL,
    source_kind TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    model TEXT,
    device TEXT,
    settings_json TEXT
);
CREATE TABLE IF NOT EXISTS minutes (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    minute INTEGER NOT NULL,
    n_frames INTEGER,
    people_mean REAL, people_max INTEGER, coverage_pct REAL,
    kpt_conf_mean REAL, missing_kpt_pct REAL, upright_measurable_pct REAL,
    insufficient INTEGER,
    facing_front_pct REAL, head_up_pct REAL, looking_down_pct REAL, upright_pct REAL,
    hand_raises INTEGER, movement REAL, sync_peak REAL, sync_events INTEGER,
    fps REAL, latency_ms_mean REAL, latency_ms_p95 REAL,
    cpu_pct REAL, mem_mb REAL, gpu_pct REAL,
    PRIMARY KEY (session_id, minute)
);
CREATE TABLE IF NOT EXISTS zone_minutes (
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    minute INTEGER NOT NULL,
    zone TEXT NOT NULL,
    people_mean REAL, insufficient INTEGER,
    facing_front_pct REAL, head_up_pct REAL, looking_down_pct REAL, upright_pct REAL,
    hand_raises INTEGER, movement REAL,
    PRIMARY KEY (session_id, minute, zone)
);
"""

MINUTE_COLS = [
    "n_frames", "people_mean", "people_max", "coverage_pct", "kpt_conf_mean", "missing_kpt_pct",
    "upright_measurable_pct", "insufficient", "facing_front_pct", "head_up_pct", "looking_down_pct",
    "upright_pct", "hand_raises", "movement", "sync_peak", "sync_events", "fps",
    "latency_ms_mean", "latency_ms_p95", "cpu_pct", "mem_mb", "gpu_pct",
]
ZONE_COLS = ["people_mean", "insufficient", "facing_front_pct", "head_up_pct", "looking_down_pct",
             "upright_pct", "hand_raises", "movement"]


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


def start_session(con, label: str, source_kind: str, model: str, device: str, settings: Dict) -> int:
    cur = con.execute(
        "INSERT INTO sessions (label, source_kind, started_at, model, device, settings_json) VALUES (?,?,?,?,?,?)",
        (label, source_kind, time.time(), model, device, json.dumps(settings)),
    )
    con.commit()
    return int(cur.lastrowid)


def save_minute(con, session_id: int, minute: int, data: Dict) -> None:
    c = data["class"]
    con.execute(
        f"INSERT OR REPLACE INTO minutes (session_id, minute, {', '.join(MINUTE_COLS)}) "
        f"VALUES (?, ?, {', '.join('?' * len(MINUTE_COLS))})",
        [session_id, minute] + [c.get(k) for k in MINUTE_COLS],
    )
    for zone, z in data["zones"].items():
        con.execute(
            f"INSERT OR REPLACE INTO zone_minutes (session_id, minute, zone, {', '.join(ZONE_COLS)}) "
            f"VALUES (?, ?, ?, {', '.join('?' * len(ZONE_COLS))})",
            [session_id, minute, zone] + [z.get(k) for k in ZONE_COLS],
        )
    con.commit()


def end_session(con, session_id: int) -> None:
    con.execute("UPDATE sessions SET ended_at=? WHERE id=?", (time.time(), session_id))
    con.commit()


def delete_session(con, session_id: int) -> None:
    con.execute("DELETE FROM sessions WHERE id=?", (session_id,))
    con.commit()


def purge_older_than(con, days: Optional[float]) -> int:
    """Retention policy: delete sessions older than `days`. Returns how many."""
    if not days:
        return 0
    cutoff = time.time() - days * 86400
    cur = con.execute("DELETE FROM sessions WHERE started_at < ?", (cutoff,))
    con.commit()
    return cur.rowcount
