# Roadmap

Goal: a scientifically defensible, privacy-preserving classroom behaviour analytics system (inspired by CMU
EduSense) that is ready for a **supervised, ethics-approved IIT Bombay pilot**. It is not meant to be an
impressive demo.

Working rules: no LLM or AI API in the app; local-only; no identities, faces, emotions, individual scores or
stored imagery; simulated results always labelled; no real recordings before approval; nothing merged to `main`
without the team's approval.

## Process for each round

1. ChatGPT reviews the branch → `CHATGPT_REVIEW.md` (numbered points).
2. Claude answers every point in `CLAUDE_RESPONSE.md`: accept, partly accept, or challenge with evidence. Claude
   then implements, tests and pushes a new `dev/round-N-...` branch with a pull request into `main`.
3. Evidence goes in `VALIDATION_RESULTS.md`, always separated into simulated / stand-in models / real data.
4. The team (Raghuram, Prof. Ramkumar Rajendran) decides what is merged.

## Status by priority (after round 1)

| # | Priority | Round-1 status | Next |
|---|---|---|---|
| 1 | Real-world pose in crowded tiered halls | Decoding chain verified with stand-in models through real rtmlib/ONNX Runtime. Dependencies resolve for macOS arm64 on Python 3.12/3.13. Real-model check script ready (`verify_pose_backend.py`) | Run on an M-series Mac and in CI (manual job). Then a public crowded-scene subset (CrowdPose/OCHuman val) for PCK and recall by person size. Tune tiling and RTMO for back rows |
| 2 | Multi-camera | Uncertainty-aware one-to-one fusion. Calibration LOO report. Per-file time offsets plus an estimator. Stress test with calibration error, latency, jitter, partial view and density | Live-stream frame buffering for offsets. Fusion of 3+ cameras tested. Tiered (non-flat) floors: per-row height model |
| 3 | Context-aware analytics | Independent-annotation evaluator (`evaluate_phases.py`) with COPUS mapping and a copy guard. Simulator results marked circular | Collect real annotations. Consider a learned phase classifier only if rules fail against annotations |
| 4 | Collective synchronisation | Sync lag only from published zones | Validate collective transitions against observer-coded events |
| 5 | Teacher–student response | Consent gate. No skeleton event times stored. ≥ 8 events. Circular-shift null | Phase-stratified null. Language says "observed change after", never "caused by" (check the dashboard text) |
| 6 | Temporal action recognition | Rules unchanged. Count-based P/R/F1 evaluator ready | Needs labelled real clips. Compare rules with a small skeleton model (e.g. ST-GCN) trained only on consented data |
| 7 | Scientific validation | Validation protocol, annotation guidelines, evaluation statistics tested against published worked examples. Interval coverage study. Change-point false-alarm study | Pre-register the protocol with the professor. Pilot data |
| 8 | Privacy | Disclosure-control module (R1–R6) with audit, sanitiser and tests. Secure deletion. Per-session baselines. OS-level offline procedure and tests | Formal threat model. Decide on banded head counts. Event-level validation mode under ethics approval |
| 9 | Performance (Apple Silicon / C-MInDS GPU) | CPU and CoreML timing plus a keypoint agreement check (script) | Run on hardware. TensorRT/CUDA provider on the GPU server. Batch RTMPose across people |
| 10 | Dashboard | Kinds of indicator (measurement / derived / inferred) shown. Observable labels. Export notes | Heatmaps from spatial cells, teaching timeline, camera health, interval display, session comparison. Accessibility audit (contrast, keyboard) |
| 11 | Deployment reliability | Config: camera allowlist, consent, offsets. Offline check script | Camera reconnection with backoff. Config schema validation with clear errors. Watchdog. Reproducible lock file (hashes) |
| 12 | Research documentation | Licences audit, privacy rules, validation protocol, indicators generated from code | Architecture diagram, mathematical definitions for every indicator, EduSense comparison, literature list with verified references, limitations |

## Round 2 (branch `dev/round-2-multimodal`, stacked on round 1)

Two flagship modules were added: **multimodal classroom interaction** (optional audio) and **Teaching Strategy
Response Analytics**. Deployment-critical fixes went first:
- drop the spurious RTMO box (a finding from the real-checkpoint run);
- camera reconnection;
- config validation.

Status per priority after round 2:
- **#2 Multimodal / multi-camera:** A/V offset and drift added.
- **#3 Context-aware:** multimodal fusion with vision-only fallback.
- **#5 Teacher–student response:** now the teaching-strategy engine.
- **#7 Scientific validation:** statistical checks of the response metrics.
- **#10 Dashboard:** two new tabs.
- **#11 Reliability:** reconnection and validation.
- **#12 Documentation:** architecture diagram, definitions, verified references.

Open items added in round 2:
- VAD benchmark on a licensed real-speech corpus plus recorded classroom noise. Silero cannot be validated with
  synthetic audio.
- Instructor-channel speech share as a measure of "lecture" needs a lapel microphone. Room-microphone-only
  setups confuse instructor and class speech (simulated failure case).
- The `transition` phase is rarely recognised (2 of 9 simulated minutes). Few training minutes; decide whether
  to merge it with "other" in the annotation scheme.
- Instructor-marked events added nothing in simulation because the simulator only marks slide changes; the
  real pilot should log question / group-task events.
- Phase-stratified null for F4, and a stratified matched baseline across lectures.
- Dashboard strip charts: label overflow on very short segments; run an accessibility check with a screen reader.
- Live-stream A/V sync (buffering) for live microphones and cameras; the current sync applies a fixed mapping.

## Open items carried from round 1

- Confirm the "Body7" dataset list and every dataset's terms from primary sources (docs/licences.md).
- Run `verify_pose_backend.py --all` on the team's own M-series Mac (CI runner numbers come from a VM), and
  compare the checksums with VALIDATION_RESULTS.md §7.
- ~~RTMO returns a box on an empty frame~~: fixed in round 2 (filter + test) and confirmed with the real checkpoint in CI.
- The keypoint stage costs about 13–65 ms per person on the CI VM, and batching barely helps. Plan for the
  C-MInDS GPU (CUDA/TensorRT provider) for halls with more than about 40 students; try RTMO for crowded halls.
- The CoreML provider fails on the YOLOX detectors: report it upstream, or try a static-shape detector export.
- Change points: false-alarm rate is still high for strongly autocorrelated series (ρ ≥ 0.8). See
  VALIDATION_RESULTS.md. Consider a model with an AR(1) cost.
- Uncertainty intervals do not include pose or rule misclassification. Add a misclassification-corrected
  interval once annotated data gives sensitivity and specificity.
- The macOS pf and Linux nftables rules have not been exercised on real machines.
- Residual disclosure risk across consecutive minutes when class size changes by one (documented). Decide whether
  to band head counts.


## Round 3 (branch `dev/round-3-review`) – answers to ChatGPT's round-1 review
- Done: R1-01 indicator-level suppression, R1-02 gap-aware change points, R1-03 CI fails on a broken demo, R1-04 per-session consent audit, R1-05 fail-closed preflight + 1 s monitor, R1-07 one estimand per metric, R1-08 guaranteed guard cleanup.
- Deferred, R1-06: real-world quality on permitted public clips (empty scenes, back-row recall, crowded occlusion, action P/R, end-to-end FPS) and benchmarks on the project Mac and C-MInDS. Needs: licence-checked clip set, C-MInDS access.
- Blocked on approvals: any real classroom recording (ethics), audio (separate approval), instructor consent.

## Round 4 (branch `dev/round-4-multicam-test`) – supervisor request: how to test multi-camera fusion
- Prof. Ramkumar asked how multi-camera fusion (occlusion, coverage in large rooms) can be tested.
- Added: staged test plan (`docs/multicamera_test_plan.md`), `staged_multicam_test.py` (simulate / run / score; compares each camera alone with the fused result against a hand-written seat sheet), `calibrate_camera.py` (floor calibration with leave-one-out error), proposed pre-registered success criteria.
- Simulated dry run only. Next: staged test with consenting volunteers in an empty classroom (2+ cameras), then a live pilot after ethics approval.
