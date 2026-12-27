# SIMULATED data – not real observations

Everything here was produced by the project's classroom simulator (`src/ceapp/simulate.py`). No camera,
microphone or person was involved. Use it to try the dashboard, the reports and the analysis scripts,
never as evidence of how the system performs in a real classroom.

- `sessions/` – three simulated 45-minute lectures:
  A (1 camera), B (2 cameras with fusion), C (video + simulated audio, simulated activity log).
  Every table of the app's database as CSV, plus `simulated_classroom.db` (open it with
  `CEAPP_DB=data/simulated/sessions/simulated_classroom.db ./run_dashboard.sh`) and
  `report_simulated_lecture_C.html` (the offline post-lecture report). Passes `audit_privacy.py`
  (no value from fewer than 5 people).
- `multicamera_validation.csv` – simulated multi-camera stress test (VALIDATION_RESULTS §4).
- `multicamera_staged/` – dry run of the staged multi-camera test (`staged_multicam_test.py simulate`):
  scores per scenario and the anonymous room positions logged for the dense, heavily occluded scenario.
- `multimodal_eval.json` – simulated audio-visual phase inference evaluation.

Regenerate: `python process_video.py --demo`, `--demo --demo-cameras 2`, `--demo-multimodal`;
`python staged_multicam_test.py simulate`; `python validate_multicamera.py`.
