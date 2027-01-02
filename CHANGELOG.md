# Changelog

What changed for the people running the app. Newest first. Numbers quoted here were measured;
see the linked docs for how.

## 0.9.0 — 2027-01-02: ready for the class test

Everything needed to run Prof. Ramkumar's class test (docs/CLASS_TEST_PLAN_NEXT_SEMESTER.md) from one command,
and to fill its pass-mark table automatically.

### Added
- `run_class` / `./run_class.sh` (`run-class` after `pip install -e .`): checks Python, `config.yaml`, model files,
  disk space and every camera, then starts the session and the local dashboard; `--check-only` for the day before.
- `check-cameras` (`python check_cameras.py`): watches each camera for a few seconds and prints frames/s received,
  longest pause, picture size, and a warning for a dark or frozen picture. Numbers only; nothing saved.
- `summarize_session.py`: one-page HTML/Markdown summary with the class-test pass marks filled from the local
  database (visible-student count with the observer sheet, 2-camera coverage, live speed, reliability, privacy).
  `run_class` writes it when a session ends (`--no-summary` to skip).
- `compare_observer.py`: the observer's counts-only sheet (5-minute slots, no names) against the session's
  per-minute counts; template `data/examples/observer_class_test_TEMPLATE.csv`.
- Per-minute live measures stored for the pass marks: delay from frame arrival to result, frames skipped,
  camera reconnects and outage seconds, the best single camera's count; each session records how it ended.
- `profile_cpu.py`: time of each step of an analysed frame on this CPU, and a comparison of thread settings.
- CI jobs: a 10-minute live test on 2 RTSP cameras built from CITIC-MTMC recordings (docs/LIVE_E2E_TEST.md) and a
  CPU profile on Linux x86 and Apple Silicon runners (docs/PERFORMANCE_CPU.md). Aggregate numbers only.
- `[WARN] Camera fusion` in the `run_class` checks when 2-3 cameras are not all calibrated.

### Changed
- The models run on every CPU thread (`model.cpu_threads: all`). Measured: a 29-person frame 463 → 264 ms on the
  workspace CPU; 1.7-1.9x faster on GitHub's Apple Silicon runner; no change on a 4-vCPU EPYC runner.
- Keypoint crops are prepared as one batch (29 people: 22.8 → 12.7 ms, same keypoints as before).
- A dropped camera is retried at most 3 s apart (was up to 10 s; `source.reconnect_max_wait_s`).
- Closing the Terminal or a system shutdown saves the session like Ctrl+C (recorded as "stopped by the computer");
  a second Ctrl+C while saving is held back.
- Mistakes in `config.yaml` are reported in one line each (YAML line and column, missing setting, wrong kind of
  value, misspelt name with a suggestion) instead of a Python traceback.
- A camera that stays down or a network stop ends `run_class` with a plain message, the saved session number
  and the summary (exit code 3).
- `download_models.py --from-release` falls back to GitHub's REST API if `gh release download` fails, and ends
  with a plain message when `gh` is missing or not logged in.

### Fixed
- **2 cameras without calibration counted students twice.** `./run_class.sh --camera 0 --camera 1` added the two
  cameras' people together (9 stand-in people seen by both cameras gave 18), and the coverage pass mark then
  passed trivially. Uncalibrated cameras now use the front camera's count only; the summary shows coverage as
  NOT MEASURED. Calibrated cameras are fused as before.
- With the front camera listed second in `config.yaml`, fusion preferred the side camera, so "facing the front"
  was unknown for the whole class. The camera marked `role: front` is now the main view wherever it is listed.
- Abort at exit in live sessions: only the newest-frame reader thread releases a camera, and live cameras are
  closed when the session ends (found by the live test).
- The crowded preset's one-stage model time was missing from `profile_cpu`, so the wrong step was named slowest.

## 0.8.0 and earlier — December 2026

Review rounds 1-8, merged into `main` on 28 Dec 2026: offline pipeline with the OS-level network audit,
multi-camera fusion, real-footage benchmarks (WILDTRACK, EPFL, CITIC-MTMC, OUC-CGE), 1/2/3-camera deployment
evaluation, the consented per-student module, multimodal audio (off by default) and teaching-strategy analytics.
Details: [collaboration/](collaboration/).
