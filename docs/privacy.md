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

1. **Network guard** (`src/ceapp/privacy.py`). When `privacy.block_network: true` (default), any attempt by Python
   code in this program to connect to a non-local address raises an error. Only `127.0.0.1` and, if you use one,
   the host of the approved IP camera in `source.input` are allowed.
   *Limit:* video decoding inside OpenCV/FFmpeg uses its own C code, which this guard does not watch. Check at the
   operating-system level as well (below).
2. **No writes of images or video.** The only file the program writes is the SQLite database.
3. **Minimum group size.** Numbers based on fewer than `min_group_size` people are not stored.
4. **Local dashboard.** Streamlit is bound to `127.0.0.1` with usage statistics off (`.streamlit/config.toml`).
5. **Retention and deletion.** Old sessions are purged automatically; any session can be deleted in the dashboard
   (Export / delete tab) or with SQL.

## How to verify yourself

- **Automated checks:** `python -m pytest -q`. `tests/test_privacy.py` checks for new image/video files, blocked
  network, localhost still working, no per-person tables, and hidden small groups.
- **Run fully offline:** turn off Wi-Fi, then run `python process_video.py --input data/sample.mp4`. It should work
  normally once the model is downloaded.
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
