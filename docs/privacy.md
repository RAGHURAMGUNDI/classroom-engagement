# Privacy design and how to check it

## What is processed and what is kept

| Data | Where it lives | How long |
|---|---|---|
| Video frames | In memory only | Dropped after each frame is analysed |
| Body keypoints | In memory only | Overwritten every frame |
| Temporary track numbers | In memory only | Forgotten 2 s after a person leaves view; reset at session end |
| Per-minute class and zone numbers | `outputs/classroom.db` (SQLite) | Until deleted, or `retention_days` (default 90) |
| Session label, model name, settings | Same database | Same |

The database never contains file paths, images, keypoints, track numbers or any per-person row.

## Built-in protections

1. **Offline at the operating-system level.** See [offline_deployment.md](offline_deployment.md). The app also
   (a) refuses camera URLs that are not listed in `privacy.approved_camera_hosts` or are not on the private LAN,
   (b) asks the OS once a minute for every socket the process holds (including native FFmpeg/ONNX code) and stops
   on anything that is not loopback or an approved camera, and (c) blocks Python-level connections
   (`src/ceapp/privacy.py`). (c) alone is not sufficient; it is a second line of defence.
2. **No writes of images or video.** The only file the program writes is the SQLite database.
3. **Statistical disclosure control** (`src/ceapp/disclosure.py`), with k = `min_group_size` (default 5):
   - **R1:** no behavioural value about fewer than k measured people is stored. This covers the class, zones,
     spatial cells, action counts, synchrony, change-point inputs (every frame needs ≥ k measured people),
     response summaries, inferred phases, baselines (z-scores, CUSUM) and exports.
   - **R2 (subtraction):** when a total and its parts are both stored (class = front + middle + back; zone = its
     cells), the hidden parts together hold 0 or ≥ k people. Otherwise more parts are hidden, smallest first.
   - **R3:** spatial cells are sub-divisions of the zones, so the two groupings cannot be differenced into a thin
     strip of seats.
   - **R4:** a value over several minutes (spatial window) needs ≥ k people in *every* minute of the window.
   - **R5:** the share of people in an accessibility-excluded area is stored only if ≥ k people are excluded *and*
     ≥ k are not. Excluded people never contribute to behaviour numbers.
   - **R6:** the teacher is one identifiable person. Their presence, movement and gesture times are analysed only
     with `teacher.consent: true`; teacher-skeleton event times are never stored in any case (only the class-level
     response summary). Instructor-provided event logs (slide changes) are stored.
   - `audit_database()` re-checks a whole database; the pipeline and the dashboard also re-apply the rules to
     databases written by older versions (`sanitize_database`), so displays and CSV exports only ever contain
     suppressed values. Tests: `tests/test_disclosure.py`.
   - **Not protected by these rules:** the head count (`people_mean`) itself is stored for every minute. It is a
     presence count, not behaviour, but a class of 1–4 people is visible as such.
4. **Local dashboard.** Streamlit is bound to `127.0.0.1` with usage statistics off (`.streamlit/config.toml`).
5. **Retention and deletion.** Sessions older than `retention_days` are deleted when the program starts, together with
   their course-profile contributions. Deleting a session (dashboard, or `storage.delete_session`)
   removes its rows from every table and then runs `VACUUM`; `PRAGMA secure_delete` is on and the journal mode is
   `DELETE` (no `-wal`/`-shm` files). A test checks that a deleted session's label no longer appears anywhere in the
   database file's bytes. Course baseline profiles are stored as one contribution per session (linked to the
   session), so deleting or purging a session also removes its contribution; the profile is pooled when read.
   Backups or copies of the database made outside the app are not covered.

## How to verify yourself

- **Automated checks:** `python -m pytest -q`. `tests/test_privacy.py` checks for new image/video files, blocked
  network, localhost still working, no per-person tables, and hidden small groups.
- **Run fully offline:** follow [offline_deployment.md](offline_deployment.md) and run `deploy/check_offline.py`.
- **Audit a database:** `python audit_privacy.py outputs/classroom.db` lists any value that breaks R1, R2 or R5.
- **Watch network connections on a Mac** while a run is going:
  ```bash
  lsof -i -P -n | grep -i python
  ```
  You should see nothing, or only `127.0.0.1` lines from the dashboard.
- **On Linux:** `ss -tunp | grep python` during a run.
- **Inspect the database:**
  ```bash
  sqlite3 outputs/classroom.db ".tables"
  sqlite3 outputs/classroom.db "SELECT * FROM minutes LIMIT 5;"
  ```

## Before using real classroom video

- Institutional ethics approval and informed consent for the classes involved.
- Agreed storage location for any approved recordings (not a general folder or Git).
- Confirmed access list for the dashboard and database.
- Agreed retention period (set `retention_days`).
- The preview window (`--preview`) shows video on screen; do not use it where others can see the screen.
