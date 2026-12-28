# Test plan: Prof. Ramkumar's class, next semester (Jan 2027 onward)

Goal: check, in a real IIT Bombay lecture, that the system runs live for a full class and that its
class-level numbers (how many students are visible, posture shares over time) agree with a human observer.
It does not measure attention, engagement or learning.

## 1. Before the first test (week 0)

- [ ] Ethics: confirm the approval covers this course and these sessions; keep the reference number in `config.yaml`.
- [ ] Tell the class in advance (slide + email): what is recorded (counts and posture shares per minute), what is not
      (no video, no images, no faces, no names), and who to contact. Students who prefer can sit in a marked zone
      that is masked out (`privacy.exclusion_zones`).
- [ ] Cameras: use the room's CCTV only with written permission from the institute (no unauthorised CCTV access).
      Otherwise two phones or webcams on tripods at the front corners, as in `docs/deployment_architecture.md`.
- [ ] Machine: one laptop (CPU is enough for 2 cameras at 2 fps with the lightweight preset) or a C-MInDS GPU node.
- [ ] Calibrate each camera once with `calibrate_camera.py` and save the seat map.
- [ ] Dry run in the empty room with 3-5 volunteers (`docs/multicamera_test_plan.md`, scripts S1-S4).
- [ ] Day before each session, on the class laptop with the cameras plugged in: `./run_class.sh --check-only`
      (add `--camera ...` if not using `config.yaml`). Every line must read OK before the lecture.

## 1b. On the day

1. Start 10 minutes before the lecture: `./run_class.sh --label "Week N"` (same camera options as the check).
2. If a line shows `[FAIL]`, follow the printed fix and run the same command again; nothing is recorded until all
   checks pass.
3. Leave the laptop running; the dashboard is at http://127.0.0.1:8501 on that laptop only.
4. At the end press Ctrl+C once: the session is saved. Note the session number it prints on the observer sheet.

## 2. Sessions

| Week | Session | Cameras | What we check |
|---|---|---|---|
| 1 | 1 full lecture | 1 | Runs 50+ min live without falling behind; no crash; outage recovery |
| 2 | 1 full lecture | 2 | Fusion vs single camera: more students found, no double counting |
| 3-4 | 2 lectures | best setting | Agreement with the human observer (below) |
| 5 | 1 lecture with an activity (poll/discussion) | best setting | Phase changes show up in the timeline |

## 3. Human reference (what we compare against)

- One observer at the back, every 5 minutes: number of students present in the room, number visible to the
  camera(s), rough count with head down. Template: `data/examples/observer_class_test_TEMPLATE.csv`
  (`minute` = minutes since the session started, `n_present`, `n_visible`, `n_head_down`).
- The observer never records names. Only counts per 5-minute slot.
- After the lecture: `python compare_observer.py --sheet <sheet.csv> --session <N>` fills the
  visible-student row of the table below (median absolute error as % of class size, PASS or MISSED).

## 4. What is measured and the pass mark

| Measure | How | Pass mark (set before testing) |
|---|---|---|
| Visible-student count | app per-minute count vs observer count at the same minute | median absolute error <= 10 % of class size |
| Coverage with 2 cameras | students found by fusion vs best single camera | fusion >= single camera in every session |
| Live speed | frames skipped, delay behind live (newest-frame reader) | delay stays < 2 s for the whole lecture |
| Reliability | crashes, camera drops recovered | 0 crashes; every drop recovered |
| Privacy | `netaudit` offline check, no images on disk | passes every session |

If a pass mark is missed we report it as missed, with the reason.

Dry run of the live-speed and reliability rows (2 live RTSP cameras from real CCTV recordings, 10 min, one
camera outage, rented 4-core CPU): delay worst 1.2 s, median 0.17-0.23 s, 0 crashes, the outage recovered.
See [LIVE_E2E_TEST.md](LIVE_E2E_TEST.md). This is not the class test; week 1 still has to show it for 50+ minutes.

## 5. What is kept

- Per-minute class aggregates in the local database (k >= 5 rule applies), observer sheets (counts only),
  run logs. No video, no images, no audio files.
- The per-student module (`docs/individual_module.md`) stays OFF unless students have signed the separate consent form.

## 6. Output for Prof. Ramkumar

A one-page summary after weeks 2 and 5: the table in section 4 filled in, with what worked, what did not,
and what to change.
