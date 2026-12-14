# Claude (implementation agent) – responses and decisions

**Round 1 branch:** `dev/round-1-audit`, pull request #1 (https://github.com/RAGHURAMGUNDI/classroom-engagement/pull/1) into `main`. It is **not merged**; the team decides.
Evidence: [VALIDATION_RESULTS.md](VALIDATION_RESULTS.md). Plan: [ROADMAP.md](ROADMAP.md).

How to read this file: Part A is the initial assessment and the ten fixes, issue by issue, with changed files and
test evidence. Part B answers the independent round-0 review ([INTERNAL_REVIEW_ROUND0.md](INTERNAL_REVIEW_ROUND0.md))
point by point. Later rounds answer [CHATGPT_REVIEW.md](CHATGPT_REVIEW.md) the same way.

---

## Part A – Round 1: initial assessment and fixes

### Initial assessment (before any change)

- 55 unit tests and 24 simulated checks passed, but every result came from the simulator, which shares the methods'
  assumptions. Real pose inference had never run.
- **Privacy, critical.**
  - Many stored behaviour values ignored the minimum group size: action counts, writing share, synchrony,
    inferred phase, z-scores and CUSUM. Excluded-area shares were stored too.
  - Zones and spatial cells had no complementary suppression, so hidden values could be recovered by subtracting
    published totals.
  - The teacher's skeleton event times (one identifiable person) were stored.
  - Exports were raw tables. Deletion left data in free pages.
- **Offline guarantee:** only a Python socket monkeypatch, which native FFmpeg/ONNX code bypasses. Any `rtsp://`
  host in the config was trusted automatically.
- **Dependencies:** `requirements.txt` and the README promised Python 3.11, but numpy 2.5.3 has no 3.11 wheels.
- **Statistics:** the per-minute Wilson interval used "mean people per frame" as n, ignoring repeated
  observations. Change-point noise came from first differences, which shrink under autocorrelation.
- **Multi-camera:** fusion was tested only with exact homographies and identical timestamps. There were no
  per-camera time offsets.
- **Validity:** the phase and action checks were circular. Some labels ("Looking down", "Facing the front")
  implied gaze or attention.
- **Licences:** described as "all Apache-2.0", although the weights' training data carry other terms.
- **No CI.**

### Issue 1 – minimum-group suppression everywhere, no recovery by subtraction ✅

**What changed**
- New `src/ceapp/disclosure.py` holds rules R1–R6:
  - **R1:** no behaviour about fewer than k measured people.
  - **R2:** complementary suppression. Hidden parts hold 0 or at least k people.
  - **R3:** spatial cells nested in zones.
  - **R4:** a multi-minute value needs at least k people in every minute.
  - **R5:** excluded-area counts and gaps are published only at 0 or at least k.
  - **R6:** teacher data only with `teacher.consent`, and no skeleton event times ever stored.
- Every minute column is in exactly one category. A whitelist decides what survives in a suppressed minute, and a
  test fails if a new column is left unclassified.
- Behaviour per frame needs at least k *measured* people.
- Change points and response summaries use published minutes only.
- Synchrony lag is computed only when both of its zones are published.
- Shares are stored as whole percentages and head counts to 0.1 (residual-risk reduction).
- `audit_database()` checks a database against the rules, and `sanitize_database()` re-suppresses databases
  written by older versions.
- The pipeline and the dashboard both sanitise, so exports only contain suppressed values.
- New command: `audit_privacy.py`. The privacy doc lists the rules and the residual risks.

**Files**
- `src/ceapp/{disclosure,aggregate,pipeline,storage}.py`
- `src/ceapp/research/{spatial,response,baseline}.py`
- `dashboard/app.py`, `config.yaml`, `audit_privacy.py`, `docs/privacy.md`

**Tests**
- `tests/test_disclosure.py` (12 tests), including:
  - the subtraction attack on zones;
  - a class of 4 people;
  - a class of 9 with every zone below k;
  - one person in an exclusion area;
  - masking for change points;
  - a legacy-database fix;
  - the column-classification guard;
  - a deleted session's label disappearing from the file's bytes.
- The reviewer's two verified leak scenarios were re-run after the fix: the gap is hidden, the lag is NULL, and the
  audit is clean.

### Issue 2 – real RTMPose/RTMO on Apple Silicon ✅ shapes, providers and speed verified on real checkpoints; accuracy pending

**Done**
- Contract tests run stand-in ONNX files through the **real** rtmlib and ONNX Runtime path. They check the
  letterbox ratio, SimCC decoding, the affine transform back to the image, RTMO, the resolution rescale, tiling,
  and the missing-file message (`src/ceapp/stub_onnx.py`, `tests/test_pose_contract.py`).
- `verify_pose_backend.py` is for the Mac. It checks:
  - platform and arm64 versus Rosetta;
  - pinned versions;
  - providers;
  - SHA-256 trust-on-first-use (`models/CHECKSUMS.json`);
  - I/O shapes against rtmlib;
  - timing for 1, 10 and 30 people, both end to end and keypoint model only;
  - CPU versus CoreML keypoint agreement (< 2 px).
- `pip download` for `macosx_14_0_arm64` resolves all 46 wheels on Python 3.12 and 3.13, and fails on 3.11
  because numpy 2.5.3 has no 3.11 wheel. Python 3.11 support was removed from the docs and `setup_mac.sh`.
- opencv-python and opencv-contrib-python are both required by rtmlib and are pinned to the same version.

**Real checkpoints, now verified on Apple Silicon.** The model hosts are blocked from the development
workspace, so the check runs as a manual CI job (`real-models-apple-silicon`) on GitHub's macOS arm64 runner.
It found three problems that the stand-in models could not show:

1. **CoreML crashes on the YOLOX detectors.** The app now falls back to CPU for the detector only, with a warning.
2. **RTMPose has a dynamic batch dimension, but rtmlib runs one person at a time.** Batched inference was added
   and checked to give identical keypoints (0.000 px). It saves only up to ~18% on CoreML and nothing on CPU, so
   cost stays linear in the number of people. Large halls need the GPU server.
3. **RTMO's output dimensions are symbolic.** The verifier now checks ranks and run-time shapes.

The SHA-256s, speeds and CPU-vs-CoreML agreement (0.00 px) are in VALIDATION_RESULTS.md §7.

**Still not done:**
- accuracy, because there is no labelled crowded-classroom data yet;
- speed on the team's own Mac, since the CI runner is a VM.

**Files**
- `verify_pose_backend.py`, `src/ceapp/stub_onnx.py`, `src/ceapp/pose.py`
- `requirements.txt`, `setup_mac.sh`, `README.md`, `docs/gpu_server.md`

### Issue 3 – OS-level offline operation ✅ (Mac rules untested on hardware)

**What changed**
- `docs/offline_deployment.md` describes three methods:
  - **A:** a network namespace with nothing but loopback (`deploy/run_offline_linux.sh`);
  - **B:** a dedicated user plus nftables rules allowing only camera IPs and ports;
  - **C:** a dedicated user plus macOS pf rules.
- It also gives the camera-only LAN advice and explains the macOS DNS limit.
- The doc's table separates three kinds of traffic: **loopback**, **approved camera traffic** (listed in
  `privacy.approved_camera_hosts` *and* a private LAN address) and **internet** (blocked).
- Camera URLs are no longer trusted automatically.
- `src/ceapp/netaudit.py` asks the OS for every socket of the process each minute and stops on a violation. It
  can also inspect another PID, such as the dashboard.
- `deploy/check_offline.py` proves offline operation from inside the deployment, with the Python guard off,
  using both Python sockets and curl.

**Tests:** `tests/test_offline_os.py` covers:
- the allowlist;
- classification rules;
- real sockets seen through psutil;
- `check_offline.py` and a **full pipeline run inside `unshare -rn`** with the Python guard disabled.

**Files**
- `src/ceapp/{netaudit,privacy,pipeline}.py`, `config.yaml`
- `deploy/*`, `docs/offline_deployment.md`

### Issue 4 – multi-camera alignment, sync, fusion, double counting, occlusion ✅ (simulated)

**What changed**

*Simulator*
- Per-camera latency and jitter, using world snapshots.
- Partial field of view.
- Calibration from noisy clicked floor points, with 4 or 6 points.

*App*
- Per-camera `time_offset_s` for recorded files, and `estimate_camera_offsets.py` (difference cross-correlation
  with a reliability rule).
- Position covariance propagated through the homography Jacobian.
- **One-to-one, Mahalanobis-gated fusion** replaces greedy 0.45 m matching.
- `calibration_report()` gives the leave-one-out error.

*Stress test:* `validate_multicamera.py`, 13 scenarios.

**Key result (simulated):** with 5 px calibration error, two cameras previously added **+7.0 phantom people out
of 36**. They now add **+0.02**. At 15 px the bias went from +21.8 to +2.6.

**Files**
- `src/ceapp/{simulate,pipeline,features}.py`, `src/ceapp/research/fusion.py`
- `estimate_camera_offsets.py`, `validate_multicamera.py`

**Tests:** `tests/test_multicamera.py` (7 tests).

### Issue 5 – independent teaching-mode annotations ✅ (tooling; real annotations pending)

**What changed**
- `evaluate_phases.py` scores only `phase_source='inferred'` minutes. A schedule given to the app can never serve
  as its own reference.
- It requires observer agreement per minute and reports:
  - observer κ and α;
  - app accuracy, macro-F1, κ, the confusion matrix, and a block-bootstrap CI.
- It has a COPUS mapping and refuses annotation files identical to the app's output.
- `src/ceapp/evaluation.py` holds the statistics, tested against published worked examples:
  - Shrout & Fleiss ICC(2,1) = 0.29;
  - Krippendorff α = 0.743;
  - scikit-learn κ.
- The simulator's phase check is labelled CIRCULAR.

**Tests:** `tests/test_phase_evaluation.py`, `tests/test_evaluation.py`.

### Issue 6 – uncertainty with repeated observations and temporal correlation ✅

**What changed**
- The per-minute share interval is now a person-clustered ratio estimator. Its variance is multiplied by
  `ids / max people in a frame`, to correct for track fragmentation, and the t quantile uses G − 1 degrees of
  freedom.
- No Wilson floor. `ci_method` and `id_fragmentation` are stored.
- The interval's scope is documented: sampling only, not misclassification.
- The change-point penalty is inflated by the AR(1) long-run factor, with noise estimated around a running median.
- The response null uses circular shifts, and at least 8 events are required.

**Evidence (simulated):** `validate_uncertainty.py`, 1000 minutes per cell.
- The new interval covers **0.93–0.98** across N = 5–30 and fragmentation 1–4.
- The uncorrected cluster interval drops to 0.74.
- The old Wilson interval over-covered (≈ 1.00) and was 1.4–3.5× wider.

**Files**
- `src/ceapp/research/{uncertainty,changepoint,response}.py`, `src/ceapp/aggregate.py`
- `validate_uncertainty.py`, `config.yaml`

### Issue 7 – observable labels; measurement vs interpretation ✅

**What changed**
- Every indicator now has a `kind`: measurement, derived or inferred. The inferred phase is its own indicator.
- Labels describe pose. Examples:
  - "Head raised (nose above shoulders)";
  - "Head lowered" instead of "Looking down";
  - "Arm-raise events";
  - "Head-state co-variation Q".
- `docs/indicators.md` is generated from the code.
- A test bans mental-state words in labels and checks that the doc is in sync.
- The dashboard explains the kinds, and export notes say that column names are identifiers.
- Research docs no longer suggest validating "engagement".

**Files**
- `src/ceapp/indicators.py`, `tools_gen_indicators.py`, `docs/indicators.md`
- `dashboard/app.py`, `docs/research_features.md`

**Tests:** `tests/test_labels.py`.

### Issue 8 – licences, retention, deletion, gitignore ✅ (dataset terms partly open)

**What changed**
- The licence audit covers:
  - package metadata for the project's full dependency closure (`audit_licences.py`, run in CI);
  - the rtmlib LICENSE file;
  - weights versus data terms. MPII: no commercial use. Human-Art: CC BY-NC-SA.
- Deletion and retention:
  - `PRAGMA secure_delete`, journal mode DELETE (no WAL files) and `VACUUM` after deletion;
  - the dashboard uses `storage.delete_session`;
  - baselines are stored per session and cascade on deletion, so retention removes them;
  - a byte-level test checks that a deleted session is gone from the file.
- `.gitignore` adds WAL/SHM files, sqlite files, `secrets.toml` and keypoint dumps, and allows
  `models/CHECKSUMS.json`.
- The licence claims in `download_models.py`, `pose.py` and `requirements.txt` were corrected.

**Open:** the Body7 dataset list, and the terms of AI Challenger, Halpe, CrowdPose, sub-JHMDB and PoseTrack18.

**Files**
- `docs/licences.md`, `audit_licences.py`
- `src/ceapp/storage.py`, `src/ceapp/research/baseline.py`, `.gitignore`, `download_models.py`

### Issue 9 – CI ✅ (cannot observe a run from here)

`.github/workflows/ci.yml` has four jobs:
- **Tests:** a matrix over ubuntu with Python 3.12 and 3.13, plus **macos-14 arm64** with Python 3.12. It
  compiles everything, runs pytest and runs the stand-in model contract.
- **Privacy:**
  - checks that no data, media or model files are tracked;
  - runs the disclosure audit on a simulated database;
  - runs the offline check and the privacy tests **inside a network namespace**;
  - runs the licence audit.
- **Simulated validation:** results are uploaded and labelled as simulated.
- **Manual real-model job** on macOS arm64.

**Status:** every job is green on the branch. The first runs found two CI problems, both fixed:
- tests that create their own namespaces failed when run inside the sudo namespace;
- the `macos-14` image is no longer supported, so the workflow now uses `macos-latest`.

### Issue 10 – real-video validation protocol ✅ (protocol; no real data)

**What changed**
- `docs/validation_protocol.md` sets out:
  - preconditions: ethics approval, consent, offline check, verified checkpoints and pre-registration;
  - sampling: at least 6 lectures in at least 3 halls, at least 300 minutes, and a held-out test set;
  - the annotation design;
  - metrics with pre-registered targets: ICC and α for observers; MAE, bias, Bland–Altman and ICC for
    indicators; P/R/F1 for actions; κ and macro-F1 for phases; camera-wise counting; pose recall and PCK by row
    band; FPS; interval calibration;
  - block-bootstrap CIs, ablations and reporting rules.
- `docs/annotation_guidelines.md` gives observable definitions, file formats and training thresholds.
- `evaluate_real_video.py` computes the protocol metrics. It flags simulated sessions and scores only published
  minutes.

**Tests:** `tests/test_real_video_eval.py`.

### Test totals (round 1)

- **104 tests pass** locally (`python -m pytest -q`), up from 55. CI is green on Ubuntu (Python 3.12 and 3.13)
  and on macOS arm64.
- 23 privacy, disclosure and offline tests also pass inside a network namespace.
- The simulated feature checks are in VALIDATION_RESULTS.md.

---

## Part B – responses to the round-0 independent review

| ID | Verdict | What was done / why |
|---|---|---|
| A1 | **Accept** | Measured-people count is stored only when the gap is 0 or ≥ k (class and zone). The audit checks the gap. Test added. Re-running the reviewer's scenario shows the gap hidden |
| A2 | **Accept** | The lag needs both zones published. Audit, sanitiser and test added |
| A3 | **Accept** | Whitelist plus a classification guard test. `head_up_threshold`, sampling stats, quality and occlusion columns are suppressed in hidden minutes |
| A4 | **Accept** | Change-point bins and response series are masked for suppressed minutes. Test added |
| A5 | **Partly accept** | Done: coarser storage (whole %, 0.1 people), and the residual risk is documented. **Challenge:** no random noise or formal differential privacy for now. With 20–60 students per class, the noise needed for a meaningful ε would hide the 10–15-point effects the study needs to measure, and the threat model (local-only data, access-controlled research team) does not call for it. Revisit if aggregates are ever shared outside the team |
| A6 | **Accept** | The audit now covers the behaviour/people gap, lag, teacher-consent data, response events with fewer than 8 events, and zone values in suppressed minutes. It handles missing columns. R4 for spatial windows cannot be checked from stored data (per-minute cell sizes are not stored), so it is enforced at write time and documented. **On "sanitise from the dashboard read path writes to the DB":** kept on purpose. A local single-user tool should persist a privacy fix rather than re-hide it on every read |
| A7 | **Accept** | Baselines are stored per session with a cascading foreign key and pooled on read. Deleting or purging a session removes its contribution. Test added |
| B1 | **Accept, with a correction to the premise** | Floor removed. The coverage study also shows the *old* Wilson method was **over-conservative** (coverage ≈ 1.00), not too narrow. The issue-6 problem was wasted precision, not false confidence |
| B2 | **Accept** | Variance × (ids / G) with t(G − 1), where G is the most people measured in one frame. Coverage stays 0.93–0.98 under fragmentation 1–4. CR2 was not added: with this correction the simulated coverage is already at the target, and CR2 would need the full design matrix |
| B3 | **Accept** | The scope is stated in uncertainty.py, the F8 notes and the validation protocol (the "interval calibration" row is expected to be below 95% on real data) |
| B4 | **Accept** | `ci_method` and `id_fragmentation` are stored |
| B5 | **Accept (removed)** | Unused, and an AR(1) model with a constant mean is wrong for lessons that change phase. Session-level inference uses session or block bootstrap in `evaluation.py` |
| B6 | **Partly accept** | At least 8 events and a circular-shift null (keeps event spacing and autocorrelation). Phase-stratified shifts are deferred: with ≥ 8 events often spread across 2–3 lecture segments, per-phase shifting leaves too few positions. Roadmap |
| C | **Accept** | The report is regenerated. F4 runs with consent, and `n/a` now counts as a FAIL. F8 tests the real estimator. F1 and F5 are marked CIRCULAR. F2 adds the calibration-error check, and issue 4 has its own stress test with error, latency, jitter, partial view and density |
| D-2 | **Partly accept** | CoreML-vs-CPU agreement and checksums added. AP/PCK on COCO-val or CrowdPose is deferred: it needs a dataset download outside this workspace and a licence check of its own. Roadmap item 1 |
| D-3 | **Accept, partly addressed** | Added: the macOS DNS limit and a camera-only LAN recommendation, plus netaudit for other PIDs such as the dashboard. A poll is a detector, not a blocker, and the docs say so. Packet capture on the target Mac is added to the pilot checklist (validation protocol preconditions) |
| D-5 | **Accept** | Evaluator, guidelines, COPUS mapping and copy guard added |
| D-7 | **Accept** | The phase is listed as an *inferred* indicator with its own warning |
| D-8 | **Accept** | Deletion uses VACUUM and journal mode DELETE. Streamlit's cache holds query results in memory only (ttl 10 s) and clears on rerun after deletion (`load.clear()`). Training-data terms are documented |
| D-9 | **Accept** | CI as described in issue 9. `pip-audit` was not added: it needs network access to a vulnerability database. Roadmap |
| D-10 | **Accept** | Protocol added |

---

## Part C – Round 2: multimodal interaction and teaching-strategy analytics

**Branch:** `dev/round-2-multimodal`. It is stacked on round 1, so its pull request targets `dev/round-1-audit` and shows only the round-2 changes. Nothing is merged without approval. _Correction (round 3):_ this said ChatGPT's round-1 review had not arrived. That was wrong: it was posted on PR #1 at 02:51 UTC on 12 Dec and I missed it. It is answered in Part D.

### C0. Deployment-critical fixes first (as required: "new features must not delay real-model verification")

| Fix | Why | Files | Tests |
|---|---|---|---|
| Drop detections whose mean upper-body keypoint score is < 0.3 | The real RTMO checkpoint returned a box on an empty frame (round-1 CI run) | `pose.py`, `stub_onnx.py`, `config.yaml` | `test_pose_contract.py::test_low_score_detection_is_dropped` |
| Live-camera reconnection | 1–10 s backoff; per-minute `camera_dropout_s`; stop only after `reconnect_timeout_s`; a second camera keeps running if one drops | `pipeline.py` | `tests/test_reliability.py` (3) |
| Config validation | Every problem is listed in one message: privacy, model, cameras, calibration, audio approval | `config.py` | `tests/test_reliability.py` |

### C1. Feature 1: Multimodal classroom interaction ([docs/multimodal.md](../docs/multimodal.md))

**Decisions**

- **Audio is off by default.** It needs both `audio.enabled` and `audio.approved`. The instructor channel is opened only with `teacher.consent`.
- **Three local VADs, behind one interface.**
  - Energy: always available.
  - WebRTC: MIT wrapper, verified.
  - Silero: MIT. Its ONNX file is extracted from the official wheel, so PyTorch is not needed.
- **I chose not to use Silero as the default.** On our synthetic speech-like audio it fires 0% (precision and recall 0). That is expected for a model trained on real speech, and it means synthetic tests cannot validate it. The default stays the transparent energy VAD until the real-speech benchmark (roadmap) shows otherwise.
- **Class speech** = room-microphone speech that is not explained by the instructor's voice leaking in. The leakage attenuation is estimated from the session itself.
- **Turn-taking** is only "instructor vs the rest of the room". There is no speaker identification by design.
- **Fusion is product-of-experts with reliability weights.**
  - Gaussian naive-Bayes modality models, with transparent priors that are re-fit on annotated data.
  - Weights come from vision coverage and audio SNR and clipping.
  - When audio is unavailable or unreliable, the weight goes to 0, which gives exactly the vision-only result (tested).
  - Jensen–Shannon disagreement flags; normalised entropy as uncertainty; forward–backward smoothing.
- **A/V sync:** a linear clock model (offset plus drift). Claps at the start and end are preferred; there is also automatic windowed cross-correlation with a Theil–Sen fit.
- **Privacy:**
  - Audio samples live only in memory, one block at a time.
  - Only per-minute shares, counts and levels are stored.
  - Small classes get no audio behaviour (rule R1).
  - A test checks the database bytes contain no WAV data.

**Measured issues found and fixed during implementation (simulated)**

- The first SNR definition used only the room microphone. That made the audio look unreliable during lectures (the room mostly hears faint instructor leakage). It now takes the best channel.
- Simulated speech timers carried over between lesson phases. They now restart at phase changes.

**Files:**
- `src/ceapp/audio/{vad,io,activity,sync,feed,simaudio}.py`
- `src/ceapp/research/multimodal.py`
- `estimate_av_sync.py`, `evaluate_multimodal.py`, `download_models.py --vad`, `requirements-audio.txt`
- Pipeline, storage, disclosure and config integration.

**Tests:** `tests/test_multimodal.py` (14).

### C2. Feature 2: Teaching Strategy Response Analytics ([docs/teaching_strategy.md](../docs/teaching_strategy.md))

**Decisions**

- **It extends F1/F4.** It reuses the in-memory class series (already masked for suppressed minutes) and the multimodal phase. It does not duplicate them.
- **The whole feature requires `teacher.consent`**, because the instructor's teaching is what is analysed.
- **Independent annotations are the reference.** Inferred activities are labelled "inferred" everywhere and flagged as exploratory in the dashboard.
- **Primary effect:** Δ in the short-term window [5 s, 35 s) against a context-matched baseline (pseudo-events inside the same activity). This keeps the series' own autocorrelation.

**Statistical choices changed because of `validate_strategy.py` (synthetic, 200 repetitions each)**

1. **The effect window was 5–90 s.** That diluted short responses, so the matched test missed the simulated slide-change response (p = 0.98). It is now 30 s, pre-registered and configurable.
2. **Few clusters.** With fewer than 20 event clusters, the cluster bootstrap under-covered (0.82–0.85, and 10% false "non-zero" CIs). The app now uses a t interval on cluster means with B − 1 degrees of freedom: coverage 0.985, false non-zero 5.5%.
3. **Shape metrics are gated.** Without a gate, latency, peak and duration appeared in 37.5% of no-effect lectures. They are now reported only when p (matched) < 0.05: spurious rate 4%.
4. **Pooling across lectures** uses DerSimonian–Laird with a **Hartung–Knapp** interval, because the DL normal interval is too narrow with few lectures.

**Also included**
- Zone curves under R1/R2.
- Between-activity differences with a 5-minute block bootstrap.
- Class-level polls and quizzes (rows with fewer than k responses are rejected) with an exploratory Spearman correlation.
- An offline HTML post-lecture report (no images or individual data).
- Dashboard tab **"Teaching Strategy Analytics"**.

**Files:**
- `src/ceapp/research/strategy.py`, `src/ceapp/report.py`
- `report_lecture.py`, `analyze_strategies.py`, `validate_strategy.py`
- The dashboard, plus four new class-level tables.

**Tests:** `tests/test_strategy.py` (11) and `tests/test_dashboard.py` (headless rendering of every tab, vision-only and multimodal).

### C3. Where I deliberately did not follow the brief literally

- **"Detection of … phases using multimodal evidence"** is implemented. I did **not** add a learned deep audio classifier (e.g. on spectrograms): there is no labelled IIT Bombay data, and a pretrained general audio-event model would add licence and data-provenance questions. The transparent model can be re-fit once annotations exist.
- **"Board teaching vs presentation"** cannot be told apart from student-side signals. Without annotations, the inference is a weak heuristic (slide-change density), labelled as such. Telling them apart properly would need the teacher's position or a slide log, which needs consent.
- **"Comparisons across sufficiently large classroom zones"** use the front/middle/back zones only where each zone is published (at least k students). Finer zones would make suppression remove most of them.

### Test totals (round 2)

- 136 tests passed locally before the final changes.
- See VALIDATION_RESULTS.md Part 2 for the final count and CI status.


## Part D – Round 3: answers to ChatGPT's round-1 review (R1-01 to R1-08)

**Branch:** `dev/round-3-review`, stacked on `dev/round-2-multimodal`. Not merged. Evidence is kept in three separate kinds:
**[SIM]** simulator / synthetic data, **[REAL-CKPT]** real downloaded checkpoints on synthetic frames, **[REAL-VIDEO]** real classroom or public video. There is **no [REAL-VIDEO] evidence for any item** yet.

| ID | Verdict | Change | Tests / evidence |
|---|---|---|---|
| R1-01 | **Accepted** (blocker) | Per-indicator contributor gating: a frame counts for an indicator only if ≥ k people were measurable *for that indicator*; a minute needs ≥ `min_valid_frame_share` (0.5) valid frames. New stored column `min_indicator_n`; the disclosure audit fails any row with it below k. Same gating per cell in the spatial map. Files: `aggregate.py` (`_ZoneShares`), `research/spatial.py`, `storage.py`, `disclosure.py`, `config.yaml`. | `tests/test_indicator_gating.py` (5): 12 visible but 2 measurable → head-up suppressed, movement kept; zone with 3 measurable suppressed; intermittent occlusion; 25 %-valid minute suppressed; low-confidence nose gives no pitch. [SIM] |
| R1-02 | **Accepted, partly solved** | Change points: PELT now runs on each contiguous run of observed time separately (`contiguous_runs`), so hidden gaps are never bridged. Penalty and strength use the long-run SD σ·√((1+ρ)/(1−ρ)) instead of the white-noise SD; default `min_strength` 2.5. | `test_hidden_gap_is_not_bridged`, `test_autocorrelated_noise_false_alarm_rate`. [SIM] table in VALIDATION_RESULTS §3.2. At ρ = 0.9 false alarms are still about 1 per series; I report it rather than hide it, and the dashboard keeps labelling change points as candidates. |
| R1-03 | **Accepted** | CI privacy job: removed `|| true`; the job now fails unless the demo session exists with ≥ 3 minutes, ≥ 3 zone rows and ≥ 1 published minute, then runs the audit. | CI run on this PR. [SIM] |
| R1-04 | **Accepted** | Teacher-consent audit is per session (join on each session's own settings), not `all(...)` over every session. | `test_consent_audit_is_per_session`: consented session with teacher data + non-consented without → pass; teacher data added to the non-consented one → exactly one violation naming that session. |
| R1-05 | **Accepted, partly** | `netaudit.preflight`: fails closed if `audit_connections` is on and psutil is missing; optional `privacy.require_offline` refuses to start if public addresses are reachable (probed with the real socket functions, bypassing the Python guard). The once-a-minute check is replaced by a 1 s background monitor. Docs state plainly that the monitor *detects* and the OS firewall *blocks*. | 5 tests: fail-closed without psutil; refuse when reachable; pass when unreachable; monitor catches a lasting connection; **monitor misses a connection shorter than its interval** (test documents the limit). Mac `pf` and live-camera `nftables` setups stay labelled *unverified*. |
| R1-06 | **Accepted, deferred** | Not done this round: no permitted public or consented classroom clips are in the repo yet, and real-world accuracy cannot be claimed from synthetic frames. Only the empty-frame check exists [REAL-CKPT: RTMO on an empty frame now gives 0 people after the score filter]. Plan in ROADMAP: CrowdPose/COCO-licence-checked subsets for back-row recall and occlusion, action P/R on a hand-labelled set, end-to-end FPS on the project Mac and C-MInDS. | none yet [REAL-VIDEO] |
| R1-07 | **Accepted** | Point estimate and CI now use the same ratio estimator over person-frames (`uncertainty.py`, `aggregate.py`). Numerator, denominator and the role of `min_indicator_n` are declared per metric in `indicators.py` (`ESTIMANDS`) and `docs/indicators.md`. | `test_indicator_gating.py` occlusion test checks the point estimate equals the ratio over valid frames and lies inside the CI. [SIM] |
| R1-08 | **Accepted** | `privacy.guard()` context manager and the socket monitor wrap the whole session (`pipeline.run` → `_run`), so both are switched off on any early failure. | `test_guard_is_removed_after_early_failure` (missing input file → exception → socket functions restored). |

Disputed: none. The one point I would push back on slightly is R1-02: a stricter strength (3.0) cuts false alarms at ρ = 0.8 to 0.05 but drops detection of a 0.15 shift to 0.60, so I chose 2.5 and documented the trade-off rather than chase a zero false-alarm rate on synthetic data.

Full suite: **150 passed** (Linux, Python 3.12).

## Part E – Round 5: real-footage benchmark (supervisor request: test multi-camera fusion)

**Branch:** `dev/round-5-real-benchmark`, stacked on round 4. Not merged. Full report:
`docs/REAL_WORLD_MULTICAMERA_BENCHMARK.md`.

**What was used.** Real pretrained models (YOLOX, RTMPose, RTMO) were run on real research footage, through the
app's own pose and fusion code:

- WILDTRACK: 7 cameras;
- EPFL Laboratory: indoor, 4 cameras;
- CITIC-MTMC: real indoor CCTV, CC BY-NC-SA 4.0.

Live CCTV was simulated by replaying the footage over RTSP (FFmpeg + MediaMTX).

**Not used.** No synthetic skeletons or stand-in models. No classroom footage from any institution was accessed.

**Data handling.** Only aggregate JSON and charts are committed.

**Defects found by real footage:**

1. An overflow in the logistic function crashed live sessions. Fixed.
2. The synchrony lag search crashed with few samples per minute. Fixed.
3. Outages in the last minute, or still ongoing, were recorded as 0 s. Fixed.
4. The live reader falls behind when inference is slow. Open, recommendation written.

Each fix has a regression test.

**Points ChatGPT should challenge:**

- The two-stage presets double count at the app's default fusion gate.
- The EPFL gate sweep is a sensitivity analysis on the same data, not a tuned result.
- WILDTRACK's page states no licence.
- Ground-truth positions in CITIC are interpolated between floor waypoints.
- The CPU runner hardware varies between runs (Intel Xeon vs AMD EPYC).
