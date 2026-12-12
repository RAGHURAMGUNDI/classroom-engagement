# Classroom Behaviour Indicators (privacy-first)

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

## Privacy rules built into the code

| Rule | How it is enforced |
|---|---|
| Runs only on your computer or the IITB GPU server | Pose model runs with ONNX Runtime locally. No cloud, no LLM, no AI API anywhere. |
| No internet at runtime | `privacy.block_network: true` blocks every outgoing connection from the program (`src/ceapp/privacy.py`). Model files are downloaded once, during setup. |
| No video or images saved | Frames are processed in memory and dropped. A test (`tests/test_privacy.py`) checks that no image/video file is created. |
| No faces, no identity | No face detection, recognition or emotion. Temporary track numbers last a few seconds and are never saved. |
| Only class-level numbers stored | SQLite holds sessions, per-minute class and zone averages, and research summaries (phase, synchrony, responses, change points, grid cells). There is no table for individual people. |
| Small groups hidden | Any minute, zone or spatial cell with fewer than `min_group_size` (default 5) people is not shown or stored. |
| Dashboard local only | Bound to `127.0.0.1`; Streamlit telemetry switched off. |
| Retention | Sessions older than `retention_days` (default 90) are deleted automatically; any session can be deleted in the dashboard. |

More detail and how to verify: [docs/privacy.md](docs/privacy.md).

## Setup on a Mac (one time)

You need **Python 3.11 or 3.12** (the Mac's built-in 3.9 is too old). Get it from
<https://www.python.org/downloads/macos/> or `brew install python@3.12`.

```bash
git clone https://github.com/RAGHURAMGUNDI/classroom-engagement.git
cd classroom-engagement
chmod +x setup_mac.sh run_dashboard.sh
./setup_mac.sh
```

The script creates a private Python environment (`.venv`), installs the packages, downloads the pose model
(the only step that needs internet) and runs the tests.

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

Speed on your Mac is not known yet. Measure it with a sample video and check the **Data quality & system** tab.

## Status and known limits

- Tested here with simulated keypoints only (55 tests and 24 validation checks, all on simulated data). The real
  pose model could not be downloaded in the build environment, so the first real run on your Mac is the true
  Stage-1 test.
- Thresholds in `config.yaml` are starting guesses. They depend on camera height and angle and must be calibrated.
- "Facing the front" assumes the camera sits near the board.
- Zones (front/middle/back) are split by image height and need adjusting per room.
- No validation yet against human observers (planned: COPUS-style observer coding).
- OpenPose was not used: its licence is non-commercial only and its Caffe build often fails on new CUDA versions.
  RTMPose/RTMO are Apache-2.0 and easier to install. OpenPose can be compared later if required.

## Moving to the C-MInDS GPU server

See [docs/gpu_server.md](docs/gpu_server.md).
