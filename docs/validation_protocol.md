# Real-video validation protocol (pilot, after ethics approval)

Status: **protocol only. No real classroom video has been processed, and no real-world accuracy figure exists
for this system yet.** Every number elsewhere in this repository comes from simulation or stand-in models.

## 1. Questions this protocol answers

1. **Pose layer:** does RTMPose/RTMO find the people and their upper-body points in IIT Bombay lecture halls
   (tiered seating, back rows small, heavy occlusion)?
2. **Indicator layer:** do the per-minute class shares (head raised, head lowered, head oriented to the front
   camera) and per-minute action counts agree with trained human observers coding the *same observable
   behaviour*?
3. **Context layer:** do inferred teaching phases agree with independent observers?
4. **Multi-camera layer:** does fusion reduce counting error without double counting, per camera configuration?
5. **Operations:** frames per second and latency on the target hardware.

It does **not** test whether any indicator measures attention, engagement or learning. That would need a
separate study design (e.g. linking to validated engagement instruments or learning outcomes).

## 2. Preconditions (all required before the first recording)

- IIT Bombay IRB/ethics approval covering video recording, the observers, storage location and retention.
- Informed consent: instructor (including `teacher.consent` for teacher-behaviour analysis), and students under
  the approved consent model, with an opt-out seating area (configure `accessibility.exclude_regions`).
- Offline deployment checked with `deploy/check_offline.py` on the machine used (docs/offline_deployment.md).
- Real checkpoints verified on that machine: `python verify_pose_backend.py --all` → `outputs/pose_check.json`
  and `models/CHECKSUMS.json` archived with the results.
- Pre-registration of this protocol (hypotheses, metrics, thresholds below) with the professor before any
  scoring, so that thresholds are not tuned after seeing results.

## 3. Data collection

- **Sessions:** at least 6 lectures, in at least 3 different halls (small room, medium room, large tiered hall),
  at least 2 instructors, covering lecture, individual work, discussion and Q&A segments. Target ≥ 300 scored
  minutes in total.
- **Cameras:** front camera near the board at 2.5–3 m height; optional side camera. Record each camera to an
  encrypted local disk approved by the ethics board. Start each recording with a **sync event** (instructor
  raises both arms for 2 s) for `estimate_camera_offsets.py`.
- **Calibration:** mark **6 or more** floor points per camera with measured room coordinates. Report
  `calibration_report()` leave-one-out error per camera (docs: fusion.py). Repeat if LOO error > 0.3 m.
- **Split:** before any tuning, set aside 2 lectures (one per instructor) as a **held-out test set**. Tune
  thresholds (`config.yaml` `features`) only on the other lectures, and report the held-out results separately.

## 4. Human annotation

Follow [annotation_guidelines.md](annotation_guidelines.md). Summary:

- **Observers:** at least 2, trained on non-study video until agreement reaches the targets below. Observers never
  see the app's output or dashboard during coding.
- **Snapshot coding (indicators):** every 30 s, pause the video and count, among visible students: head raised,
  head lowered, head oriented to the front camera, arm raised.
- **Event coding (actions):** mark the time of each hand raise, stand-up, stretch, turn to a peer (class level,
  no identity, no seat).
- **Teaching mode:** start/end of each segment (lecture, individual work, discussion, Q&A, transition), or COPUS
  2-minute codes (Smith et al., 2013) mapped as in `evaluate_phases.py`.
- 20 % of minutes are double-coded by all observers for agreement; the rest may be split.

## 5. Processing

1. Run the app on each recording, once per single camera (`--input` one file) and once fused (both cameras,
   with measured `time_offset_s`). Same `config.yaml` for all sessions in the test set (commit hash recorded).
2. `python audit_privacy.py` must pass on the results database.
3. Scoring:
   - `python evaluate_real_video.py --session ID --label "<hall>/<camera>" --snapshots ... --events ... --out ...`
   - `python evaluate_phases.py --session ID obsA.csv obsB.csv` (inferred phases only, schedule NOT given)
4. Pose layer: export 200 frames per hall (stratified by row: front/middle/back), have observers mark people and
   5 upper-body points (nose, shoulders, wrists) in CVAT or similar on the encrypted machine, and compute person
   detection recall/precision (IoU ≥ 0.5) and PCK@0.5 of head–shoulder distance, per row band.

## 6. Metrics and pre-registered targets

| Layer | Metric | Unit of analysis | Target (pilot) |
|---|---|---|---|
| Observer reliability (indicators) | ICC(2,1); Krippendorff's α (interval) | minute | ≥ 0.75 (else indicator not scored) |
| Observer reliability (phases) | Cohen's κ / Krippendorff's α (nominal) | minute | ≥ 0.70 |
| Indicators: app vs observers | MAE (percentage points), bias, Bland–Altman 95% limits, ICC(2,1) | minute, CI by 5-min block bootstrap | MAE ≤ 10 pts, ICC ≥ 0.6 |
| Actions | precision, recall, F1 (count-based within minutes) per action | minute | F1 ≥ 0.7 for hand raise |
| Phases | accuracy, macro-F1, Cohen's κ vs observer consensus | minute | κ ≥ 0.6 |
| Multi-camera | count MAE single vs fused; double-count rate (fused count − observer count, when positive) | minute | fused MAE < single MAE |
| Pose | person recall/precision; PCK@0.5 | person, by row band | report only (no target yet) |
| Speed | median and 10th-percentile FPS; p95 latency | session | ≥ 2 FPS analysed on target hardware |
| Uncertainty calibration | share of minutes where the observer share falls inside the app's 95% interval | minute | report (expected < 95%, since the interval omits pose error) |

All metrics are reported **per camera, per hall and per row band**, with the number of minutes, and with
confidence intervals that resample whole 5-minute blocks or whole sessions (never single minutes, which are
correlated).

## 6b. Multimodal and teaching-strategy additions (only with audio approval and instructor consent)

- **Audio approval:** a separate IRB item for microphones. Use the instructor lapel microphone only with the
  instructor's written consent (`teacher.consent`), plus one room microphone. Nothing is recorded by the app; if
  recordings are made for validation, they follow the same encrypted storage and retention as video.
- **Speech-activity reference:** observers mark who is speaking in 10 s windows on a 20 % sample of minutes
  (instructor / student(s) / both / nobody), blind to the app. Metrics:
  - per-window precision, recall and F1 of instructor speech and class speech;
  - MAE of the per-minute shares;
  - turn-change count agreement (ICC).
- **VAD benchmark before the pilot:** compare energy, WebRTC and Silero on a licensed real-speech corpus mixed
  with recorded empty-room noise at 0–30 dB SNR (synthetic tests cannot validate Silero).
- **Synchronisation:** clap at start and end of each session; report the residual after correction (target
  < 100 ms) on a third, held-out clap.
- **Phase comparison:**
  - run `evaluate_multimodal.py` in REAL mode on annotated lectures (leave-one-lecture-out): rules vs vision vs
    audio vs fused vs fused + events;
  - report κ and macro-F1 with lecture-bootstrap CIs;
  - report the share of conflict minutes and the observers' verdict on them.
- **Teaching-strategy analytics:** activities and events from independent observers only; inferred activities
  are not used for conclusions. Pre-register:
  - event types (e.g. question posed, slide change, start of group work);
  - indicators;
  - windows (30 s / 90 s);
  - the primary metric: Δ against a context-matched baseline.

  Pool lectures with random effects (Hartung–Knapp CI) and report I². Treat poll and quiz correlations as
  exploratory, with at least 10 lectures.

## 7. Ablations (on the tuning set; repeated once on the test set)

- single camera vs fused; calibration with 4 vs 6+ points; with vs without time-offset correction;
- adaptive vs global head threshold (F6/F8); personal reference on/off;
- presets: lightweight vs balanced vs crowded (RTMO) in the large hall;
- adaptive sampling (F9) on/off: indicator MAE and FPS;
- multimodal: audio off / room microphone only / both channels; energy vs WebRTC vs Silero VAD; with vs without
  temporal smoothing; with vs without instructor events (`evaluate_multimodal.py` lists these conditions).

## 8. Reporting rules

- Report every pre-registered metric, including failures. Do not drop halls or sessions after seeing results.
- Keep tuning-set and held-out results separate; the headline numbers are the held-out ones.
- Keep simulated, stand-in-model and real-video results in separate tables, each labelled.
- Store only the aggregate result files and observer counts. Observers' working files that contain timestamps of
  individual actions stay on the encrypted machine and are deleted with the video at the end of retention.
