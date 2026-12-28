# Examples and templates (no real data)

| File | Used by | What to do with it |
|---|---|---|
| `two_camera_config.yaml` | `process_video.py`, `staged_multicam_test.py` | Example `cameras:` block for a 10 m × 12 m room. Replace addresses and calibration with yours. |
| `calibration_marks_cam0_front.csv`, `calibration_marks_cam1_side.csv` | `calibrate_camera.py --pairs` | Example tape-mark positions (pixels ↔ metres), made from a camera model. Leave-one-out error 0.04 m. |
| `seat_plan_8x8.csv` | `staged_multicam_test.py coverage` / `score` | 64 seats with room coordinates. With the example config, 63 seats are seen by both cameras and R8-8 (back-right corner) only by the front camera. |
| `S4_blocked_seats_TEMPLATE.csv` | `staged_multicam_test.py score` | Seat sheet for the occlusion scenario (`blocked` = someone sits right in front). |
| `S8_mock_lecture_seats_TEMPLATE.csv`, `S8_mock_lecture_cues_TEMPLATE.csv` | mock lecture | Seats with arrival/leave times (`from_s`, `to_s`) and the timed cue sheet. |
| `lecture_activities.csv` | Teaching Strategy Analytics | Instructor's activity log (`board_teaching`, `presentation`, `questioning`, `group_discussion`, `independent_problem_solving`, `transition`). |
| `lecture_phase_schedule.csv` | `context.schedule_csv` | Lecture phases (`lecture`, `individual_work`, `discussion`, `qa`, `transition`). |
| `teaching_events.csv` | strategy analytics | Timed teaching events. |
| `polls_class_level_EXAMPLE.csv` | `read_polls` | Class-level poll/quiz results only; rows with fewer than 5 responses are rejected. |
| `observer_snapshots_TEMPLATE.csv`, `observer_events_TEMPLATE.csv` | `evaluate_real_video.py` | Blank sheets for human observers (see `docs/annotation_guidelines.md`). |
| `observer_class_test_TEMPLATE.csv` | `compare_observer.py` | Class-test observer sheet: one row per 5-minute slot (`minute` since session start, `n_present`, `n_visible`, `n_head_down`). Counts only; any other column (names, notes) is refused. |
