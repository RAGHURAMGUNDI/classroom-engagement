# Classroom Behaviour Indicators

Research prototype for the IIT Bombay project **"Real-Time Classroom Engagement Using Computer Vision"**
(Prof. Ramkumar Rajendran).

The app watches permitted classroom video, finds each person's body pose with a local model, and turns it into
simple **class-level** numbers every minute: how many students face the front, have their head up or down, raise
hands, how much the class moves, and how often students react together. Results appear in a local dashboard for
the instructor.

> These are **observable behaviour indicators**, not measures of attention, interest or learning. They have not yet
> been validated against human observers. Validation is the next research step.

## System architecture

![IIT Bombay classroom behaviour analytics architecture](docs/architecture.svg)

*Figure 1. High-level architecture of the current research prototype, inspired by CMU EduSense. Privacy safeguards and real-world deployment remain subject to validation.*

## Research features (EduSense-inspired)

| # | Feature | What it adds |
|---|---|---|
| F1 | Context-aware recognition | Lecture phase per minute (schedule or inferred) and "phase-consistent posture" |
| F2 | Occlusion-aware multi-camera fusion | Occlusion estimate per person; calibrated cameras merged so each person counts once |
| F3 | Collective synchronisation | Group synchrony index Q, collective transitions, front-to-back lag |
| F4 | Teacher–student response mapping | Class change after teacher gestures/walks/slide changes, with permutation test |
| F5 | Temporal skeleton actions | Hand raise vs stretch, stand up, writing, turn to peer from 3 s skeleton windows |
| F6 | Adaptive baseline | Per-zone head threshold calibrated to the camera; z-scores vs the class's own level; course baseline |
| F7 | Spatial participation inequality | Grid cells (≥ 5 people), Gini coefficient, front-to-back gradient |
| F8 | Accessibility & uncertainty | 95% intervals, "uncertain" flags, unknown ≠ no, personal head reference, excluded regions |
| F9 | Dynamic resolution & sampling | Analysis rate and frame scale adapt to hardware and class activity; tiled detection |
| F10 | Change-point detection | PELT on 10 s bins at session end; live CUSUM alerts |

Methods, settings and limits: [docs/research_features.md](docs/research_features.md).
Each feature has its own tests (`tests/test_fNN_*.py`) and validation scenario:
`python validate_research_features.py` → [docs/validation_report.md](docs/validation_report.md)
(simulated data with known answers; real-data validation is still needed).

Try them all on a simulated class: `python process_video.py --demo --demo-cameras 2`

## Flagship research modules (round 2)

| Module | What it adds | Docs |
|---|---|---|
| **Multimodal classroom interaction** (optional audio, **off by default**) | Local voice-activity detection (energy / WebRTC / Silero) on approved microphone channels: instructor and class speech shares, overlap, turn changes, relative acoustic activity; audio-video clock offset and drift; teaching-phase fusion of vision, audio and instructor-marked events with reliability weights, automatic vision-only fallback, disagreement flags and uncertainty | [docs/multimodal.md](docs/multimodal.md) |
| **Teaching Strategy Response Analytics** (needs instructor consent) | Event-aligned class response curves; latency, magnitude, duration, recovery; context-matched baselines; cluster-aware intervals; zone comparisons; between-activity comparisons; pooling across lectures (random effects); exploratory links to class-level polls and quizzes; post-lecture reports; dashboard tab "Teaching Strategy Analytics" | [docs/teaching_strategy.md](docs/teaching_strategy.md) |

No transcription, voice identification, emotion recognition or stored audio. Speech activity is not engagement,
posture is not attention, and associations in time are not causes.

Try both on SIMULATED data (simulated class, simulated microphones, simulated observer annotations):

```bash
python process_video.py --demo-multimodal          # also writes outputs/reports/session_<id>.html
./run_dashboard.sh                                 # tabs "Multimodal timeline" and "Teaching Strategy Analytics"
python analyze_strategies.py                       # pool lectures
python evaluate_multimodal.py --quick              # vision vs audio vs fused, ablations (simulated)
python validate_strategy.py --reps 100             # statistical checks of the response metrics
```

Real audio (after approval only): `pip install -r requirements-audio.txt`, optionally
`python download_models.py --vad`, set `audio.enabled`, `audio.approved`, `audio.source`, `audio.channels`,
and measure clock offset/drift with `python estimate_av_sync.py --wav ... --video-claps ...`.
Architecture diagram and definitions: [docs/multimodal.md](docs/multimodal.md). References:
[docs/references.md](docs/references.md).

## Privacy rules built into the code

| Rule | How it is enforced |
|---|---|
| Runs only on your computer or the IITB GPU server | Pose model runs with ONNX Runtime locally. No cloud, no LLM, no AI API anywhere. |
| No internet at runtime | Enforced by the operating system ([docs/offline_deployment.md](docs/offline_deployment.md): network namespace, per-user firewall, or a camera network without internet). Inside the app: only listed LAN cameras may be opened, every socket of the process is audited through the OS once a minute, and Python-level connections are blocked. Model files are downloaded once, during setup. |
| No video or images saved | Frames are processed in memory and dropped. A test (`tests/test_privacy.py`) checks that no image/video file is created. |
| No faces, no identity | No face detection, recognition or emotion. Temporary track numbers last a few seconds and are never saved. |
| Only class-level numbers stored | SQLite holds sessions, per-minute class and zone averages, and research summaries (phase, synchrony, responses, change points, grid cells). There is no table for individual people. |
| Small groups hidden | No behavioural number about fewer than `min_group_size` (default 5) people is stored or exported, including action counts, synchrony, change points, response summaries and spatial cells; hidden parts cannot be recovered by subtracting published totals (`src/ceapp/disclosure.py`, `python audit_privacy.py`). |
| Dashboard local only | Bound to `127.0.0.1`; Streamlit telemetry switched off. |
| Retention | Sessions older than `retention_days` (default 90) are deleted automatically; any session can be deleted in the dashboard. Deletion overwrites freed pages (`secure_delete`, `VACUUM`). |

More detail and how to verify: [docs/privacy.md](docs/privacy.md).

## Setup on a Mac (one time)

You need **Python 3.12 or 3.13** (the Mac's built-in 3.9 is too old). Get it from
<https://www.python.org/downloads/macos/> or `brew install python@3.12`.

```bash
git clone https://github.com/RAGHURAMGUNDI/classroom-engagement.git
cd classroom-engagement
chmod +x setup_mac.sh run_dashboard.sh
./setup_mac.sh
```

The script creates a private Python environment (`.venv`), installs the packages, downloads the pose model
(the only step that needs internet) and runs the tests.

## Quick start: a live class in one command

After the one-time setup below, on the class laptop:

```bash
cd classroom-engagement
./run_class.sh --check-only --camera 0     # 1. day before: checks only, starts nothing
./run_class.sh --camera 0 --label "Week 1" # 2. in class: checks again, then starts
```

`run_class` checks, in order: Python version, `config.yaml`, the pose model files for the chosen preset,
free disk space for the database, and every camera (it reads one frame into memory to get its size and drops
it). Each problem is printed as `[FAIL]` with what to do, and nothing starts until all checks pass. Then it starts
the session and the dashboard at <http://127.0.0.1:8501> (this computer only). **Ctrl+C ends the class**; the
data so far is saved. A second Ctrl+C closes the dashboard.

When the session ends, `run_class` also writes a one-page summary, `outputs/reports/summary_<N>.html`, with the
class-test pass marks filled in from the database: 2-camera coverage, live speed (delay from frame arrival to
result), reliability (how the session ended, camera reconnects) and privacy (network audit, no media files, no
small-group values). Add the observer's counts-only sheet afterwards to fill the visible-student row:

```bash
python summarize_session.py --session 12 --sheet observer_week3.csv
python summarize_session.py --session 12 --session 13 --sheet 12=wk3.csv --sheet 13=wk4.csv   # one column per session
```

| Situation | Command |
|---|---|
| Built-in webcam | `./run_class.sh --camera 0` |
| Two cameras, not calibrated | `./run_class.sh --camera 0 --camera 1` (first = front camera; counts come from the front camera only, the second is not added, so nobody is counted twice) |
| Two cameras, fused | calibrate each with `calibrate_camera.py`, list them with their `room_points` in `config.yaml`, run without `--camera` |
| Approved classroom IP camera | add its LAN address to `privacy.approved_camera_hosts`, then `./run_class.sh --camera rtsp://192.168.1.50/stream` |
| Cameras and calibration from `config.yaml` | `./run_class.sh` (no `--camera`) |
| Fixed length | `--minutes 55` |
| Without dashboard | `--no-dashboard` |
| Without the end-of-session summary | `--no-summary` |

**Camera health check.** `run_class` reads one frame per camera; to see that a camera keeps sending pictures,
run `check-cameras` (or `python check_cameras.py`), with the same `--camera` options, for example
`check-cameras --camera 0 --camera 1 --seconds 30`. Per camera it prints the frames per second actually received,
the longest pause between two frames, the picture size, and a warning when the picture is very dark (lens cap,
lights off) or frozen. Frames stay in memory and are dropped at once; only the numbers are printed.

**Stopping and mistakes.** Ctrl+C, closing the Terminal window and a shutdown all save the minutes recorded so far
and mark how the session ended; a second Ctrl+C while saving is held back until the save is done. If a camera stays
down or the network check stops the session, `run_class` prints why, the saved session number and the summary
(exit code 3) instead of a Python traceback. Mistakes in `config.yaml` are reported in one line each: a YAML
error with its line and column, a missing setting with its shipped value, a wrong kind of value
(`features.head_up_ratio must be a number`), and a misspelt name as a warning with a suggestion
(`unknown setting 'privacy.min_group_sise' is ignored. Did you mean 'privacy.min_group_size'?`).

`--camera` replaces the cameras in `config.yaml`, including their calibration; for calibrated 2-3 camera setups
list them in `config.yaml` and run without `--camera`. After `pip install -e .` (done by `setup_mac.sh`) the same
command is also available as `run-class`. All options: `./run_class.sh --help`.

## Using it

Every new Terminal window: `cd classroom-engagement && source .venv/bin/activate`

1. **Try the dashboard with a simulated class** (no camera or video needed):
   ```bash
   python process_video.py --demo
   ./run_dashboard.sh            # then open http://127.0.0.1:8501
   ```
2. **Check the model on one photo** (of consenting team members or a public image):
   ```bash
   python check_setup.py path/to/photo.jpg --show
   ```
3. **Analyse a video** (public sample or approved recording only):
   ```bash
   python process_video.py --input data/sample.mp4 --label "Test lecture 1"
   ```
4. **Live webcam test** (window shown on screen, never saved; press q to stop):
   ```bash
   python process_video.py --input 0 --label "Webcam test" --preview
   ```

Useful options: `--preset lightweight|balanced|crowded`, `--device cpu|cuda`, `--fps 2`, `--max-minutes 10`.
All settings, including every threshold, are in [config.yaml](config.yaml).

## What each number means

| Indicator | How it is calculated | What it does NOT mean |
|---|---|---|
| Facing the front | Nose centred between the ears (or shoulders) → head points towards the camera near the board | Not the same as paying attention |
| Head up / Looking down | Nose at least 0.45 shoulder-widths above the shoulder line, or not | Looking down is often note-taking; writing, reading, laptop and phone look alike |
| Upright posture | Shoulder-to-hip line within 20° of vertical; only when hips are visible | Posture alone says little; forward/back lean is hard to see from the front |
| Hand raises | Wrist above nose and elbow above shoulder for ≥ 1 s, counted once | Stretching can look similar; few questions ≠ disengaged |
| Movement | Upper-body point movement per second, scaled by shoulder width | Writing and discussion also move |
| Synchrony (peak) | Largest share of students whose head direction flipped in the same 3 s window | Shows a shared reaction, not whether it helped |

Every per-person value is smoothed over 10 s, combined across the class, and averaged per minute. The dashboard
also shows each minute's data quality: people visible, model confidence, missing body points, processing speed.
Full definitions: [docs/indicators.md](docs/indicators.md).

## How it works

```
video file / webcam / approved IP camera
        │  frames stay in memory, ~2 per second analysed
        ▼
pose model (RTMPose or RTMO, local ONNX Runtime)  ── 17 body points per person
        ▼
upper-body rules (src/ceapp/features.py)          ── facing, head up, hand, movement
        ▼
short anonymous tracking + 10 s smoothing          ── IDs forgotten after 2 s
        ▼
per-minute class & zone averages (aggregate.py)    ── groups < 5 hidden
        ▼
SQLite (outputs/classroom.db)  ──►  local dashboard (127.0.0.1)
```

| Folder / file | Purpose |
|---|---|
| `src/ceapp/` | All the logic (pose, features, tracking, aggregation, storage, privacy) |
| `dashboard/app.py` | Local dashboard |
| `run_class.py` / `run_class.sh` | One-command live class: checks cameras, config, models, then starts |
| `check_cameras.py` (`check-cameras`) | Watches each camera for a few seconds: frames/s, pauses, dark or frozen picture |
| `profile_cpu.py` | Times each step of one analysed frame on this CPU (detector, keypoints, counts); compares thread settings |
| `summarize_session.py` | One-page class-test summary: the pass-mark table filled from the database (+ observer sheet) |
| `compare_observer.py` | Observer sheet vs app counts for one session (visible-student pass mark) |
| `process_video.py` | Analyse a video, webcam or stream; `--demo` for simulated data |
| `check_setup.py` | Stage-1 check on a single image |
| `download_models.py` | One-time model download |
| `src/ceapp/research/` | The ten research features (F1–F10), one module each |
| `src/ceapp/simulate.py` | Simulated classroom for tests, validation and demos (never real data) |
| `validate_research_features.py` | Per-feature validation with known answers → `docs/validation_report.md` |
| `tests/` | Feature rules, privacy checks and one test file per research feature (`python -m pytest -q`) |
| `docs/` | Privacy, indicators, GPU server, licences |

## Choosing a model preset

| Preset | Models | Use when |
|---|---|---|
| `lightweight` (default) | YOLOX-tiny + RTMPose-s | Laptop CPU, first tests |
| `balanced` | YOLOX-m + RTMPose-m | GPU server, better accuracy |
| `crowded` | RTMO-m (one stage) | Many overlapping students; speed does not drop as much with more people |

Speed on the class Mac is not known yet. Measure it once with `python profile_cpu.py --threads default,all`
(time of each step, numbers only) and keep the faster `model.cpu_threads` setting. Measured on other machines
(a 29-person stand-in frame took 264-667 ms after the Jan 2027 speed-up): docs/PERFORMANCE_CPU.md.

## Status and known limits

- **Nothing here has been validated on real classroom video.** Indicator and feature results come from the
  simulator. The real RTMPose/RTMO/YOLOX checkpoints have been run on GitHub's Apple Silicon runner, which
  checked shapes, CPU-vs-CoreML agreement and speed, but not accuracy (collaboration/VALIDATION_RESULTS.md §7).
  The CoreML provider fails on the YOLOX detector, and the app falls back to CPU for it. On your Mac, run
  `python verify_pose_backend.py --all`. The real-video plan is [docs/validation_protocol.md](docs/validation_protocol.md).
- Review round 1 (Dec 2026): see [collaboration/](collaboration/) for the issue-by-issue changes, test evidence,
  the independent review, and the roadmap. Since 28 Dec 2026 daily work goes straight to `main` after the full test
  suite passes; anything risky goes to a `dev/` branch and a pull request first. Changes are listed in [CHANGELOG.md](CHANGELOG.md).
- Python 3.12 or 3.13 (numpy 2.5.3 has no 3.11 wheels).
- Thresholds in `config.yaml` are starting guesses. They depend on camera height and angle and must be calibrated.
- "Head oriented to the front camera" assumes the camera sits near the board.
- Multi-camera fusion depends on calibration quality: use 6+ floor points and check `calibration_report()`.
- Live cameras that drop are re-opened automatically (retries at most `source.reconnect_max_wait_s` = 3 s apart;
  the session stops after `source.reconnect_timeout_s` = 120 s). A 10-minute live test on 2 RTSP cameras (real CCTV recordings, CPU only) stayed
  within 1.2 s of live, recovered a 20 s outage and exited cleanly: [docs/LIVE_E2E_TEST.md](docs/LIVE_E2E_TEST.md). Time-offset correction between cameras applies to recorded files only (see the roadmap).
- Model weights carry training-data terms, some non-commercial ([docs/licences.md](docs/licences.md)).
- OpenPose was not used: its licence is non-commercial only and its Caffe build often fails on new CUDA versions.

## Moving to the C-MInDS GPU server

See [docs/gpu_server.md](docs/gpu_server.md).
