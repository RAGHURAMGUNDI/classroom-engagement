# Validation results

Results are grouped by where the data comes from, and every table says which group it belongs to:

- **SIMULATED**: the built-in simulator. It shares the methods' assumptions, so these are implementation checks.
- **STAND-IN MODELS**: tiny ONNX files with the real models' inputs and outputs but fixed outputs. They test the decoding chain only.
- **REAL MODELS, NO CLASSROOM DATA**: the released RTMPose/RTMO/YOLOX checkpoints, run on GitHub's Apple Silicon
  runner (`macos-latest`, macOS 26 arm64 virtual machine) on synthetic frames. This checks shapes, providers,
  agreement and speed, **not accuracy**.
- **REAL CLASSROOM DATA**: none yet. No classroom video has been processed.

Round 1, branch `dev/round-1-audit`, 12 Dec 2026. Environment: Linux x86_64, Python 3.13, onnxruntime 1.29.0.

## 1. Automated tests

| Suite | Result |
|---|---|
| `python -m pytest -q` (all) | **103 passed** (was 55 before round 1) |
| Privacy, disclosure and offline tests inside a network namespace with no network (`unshare -rn`, loopback only) | 23 passed, 1 skipped (the UDP-route probe skips when there is no IPv4 route, as intended) |
| `deploy/check_offline.py` inside the namespace | `OFFLINE: OK` (Python sockets, DNS and native curl all blocked) |
| `audit_privacy.py` on a simulated 4-minute session | no violations |
| `audit_licences.py` (project dependency closure, 49 packages) | 0 forbidden, 0 to review |
| `python -m compileall` | OK |
| GitHub Actions CI (`.github/workflows/ci.yml`) | All jobs green on `dev/round-1-audit`: tests on ubuntu py3.12 and py3.13 and **macOS arm64** py3.12 (100 passed, 3 skipped on macOS, where Linux namespaces are unavailable); privacy job including tests inside a `sudo unshare -n` namespace; simulated validation. Two problems were found and fixed: the nested namespace permissions and the retired `macos-14` image |

## 2. Feature checks, SIMULATED (`validate_research_features.py`, 25 checks)

**25/25 passed** in about 11 minutes. The full table is in `docs/validation_report.md`. Changes from the previous
report:

- F1 (phase accuracy 0.80) and F5 (action accuracy 1.00) are now marked **CIRCULAR**.
- F4 runs with `teacher.consent: true`, and `n/a` now counts as a fail. Results: slide-change response +11.7 points
  (p = 0.005); no false finding after gestures (p = 0.82); 30/30 gestures detected.
- F8 now tests the actual estimator. Coverage is 0.93, 0.96 and 0.99 for N = 8, 15, 30 with id fragmentation 1, 2, 4.
- F2 adds a new check: count bias with 5 px calibration error is +0.00, down from +7.0 with the old fusion.
- F10: 0.99 of 15-point shifts are found; false changes per lecture fell from 0.10 to 0.00 with the
  autocorrelation-aware penalty.

## 3. Uncertainty coverage, SIMULATED (`validate_uncertainty.py --reps 1000`)

The simulated students have different propensities, and their frames are strongly persistent (logit AR(1),
ρ = 0.97 at 2 fps). The target is 95% coverage. Only sampling error is modelled; pose misclassification is not.

| N students | id fragmentation | Wilson, old: coverage / width | Cluster, no correction | **Cluster + fragmentation correction (current)** |
|---|---|---|---|---|
| 5 | 1 | 1.000 / 0.62 | 0.939 / 0.46 | **0.939 / 0.46** |
| 5 | 4 | 1.000 / 0.62 | 0.752 / 0.21 | **0.971 / 0.55** |
| 8 | 2 | 1.000 / 0.54 | 0.870 / 0.23 | **0.953 / 0.37** |
| 15 | 1 | 1.000 / 0.42 | 0.945 / 0.23 | **0.945 / 0.23** |
| 15 | 4 | 1.000 / 0.42 | 0.753 / 0.12 | **0.976 / 0.27** |
| 30 | 1 | 1.000 / 0.32 | 0.926 / 0.15 | **0.926 / 0.15** |
| 30 | 4 | 1.000 / 0.32 | 0.738 / 0.09 | **0.977 / 0.18** |

What the table shows:

- The old interval was conservative, not too narrow: it covered every time, at 1.4–3.5× the width needed.
- Ignoring track fragmentation would give false confidence (coverage 0.74).
- The current method covers 0.93–0.98. It is slightly low at N = 30 without fragmentation (0.926).

## 4. Multi-camera stress test, SIMULATED (`validate_multicamera.py`, 3 min × 2 seeds per scenario)

Every frame goes through the app's full path (features → occlusion → calibrated room coordinates → teacher removed →
fusion), and the result is matched to the simulated seats within 1 m. The simulator assumes a flat floor and a
fixed seated height, so these numbers are an upper bound on real performance.

| Scenario | Recall | Duplicates /100 | Count bias | Location median / p90 (m) |
|---|---|---|---|---|
| 1 camera, 6×6 | 1.000 | 0.04 | −0.01 | 0.03 / 0.09 |
| 2 cameras, ideal | 1.000 | 0.04 | +0.02 | 0.03 / 0.09 |
| 2 cameras, calibration error 5 px | 1.000 | 0.06 | **+0.02** (old fusion: +7.01) | 0.12 / 0.31 |
| 2 cameras, calibration error 15 px | 0.901 | 6.73 | **+2.56** (old: +21.84) | 0.35 / 0.74 |
| 2 cameras, calibration error 30 px | 0.726 | 20.75 | +5.83 (old: +27.19) | 0.47 / 0.76 |
| 2 cameras, 15 px, only 4 calibration points | 0.862 | 6.75 | +2.56 | 0.38 / 0.72 |
| side camera 1.5 s late, not corrected | 1.000 | 0.06 | +0.02 | 0.03 / 0.09 |
| side camera 1.5 s late, corrected | 1.000 | 0.04 | +0.01 | 0.03 / 0.09 |
| jitter 0–0.5 s | 1.000 | 0.04 | +0.00 | 0.03 / 0.09 |
| side camera sees 60% of room | 1.000 | 0.04 | +0.02 | 0.03 / 0.09 |
| 1 camera, dense 10×9, heavy occlusion | 0.945 | 0.03 | −4.94 | 0.03 / 0.08 |
| 2 cameras, dense 10×9, heavy occlusion | 0.998 | 0.05 | −0.07 | 0.03 / 0.08 |
| dense + 15 px + 1.5 s not corrected | 0.887 | 16.34 | +6.84 (old: +23.35) | 0.27 / 0.48 |

The "old" figures come from the same scenarios run with the previous greedy 0.45 m fusion, before it was replaced
in this round.

**Honest reading of the table:**

- Calibration error is the main risk for double counting. Fusion is now robust at 5 px but still overcounts at
  15–30 px. Hence the advice to use 6 or more calibration points and check the leave-one-out error.
- Camera latency barely changed posture agreement *in this simulator*, because simulated students hold a posture
  for 6–30 s and most posture comes from the front view. Real fast actions will be more sensitive, so latency
  still needs correcting on real video.
- Offset estimation (`estimate_camera_offsets.py --simulate`) recovered true offsets of 0, 0.75 and 1.5 s exactly
  at 0.25 s resolution. Peak correlations were low (0.25–0.29), but the peaks were sharp (second-best ratio
  ≈ 0.2). The simulator cannot produce a negative latency.

## 5. Change-point false alarms under autocorrelation, SIMULATED

Each cell is 100 series of 270 bins, with innovation SD 0.03 and a 15-point shift for the detection rate.

| Lag-1 autocorrelation ρ | False changes per series, old → new | Detection, old → new |
|---|---|---|
| 0.0 | 0.00 → 0.00 | 1.00 → 1.00 |
| 0.6 | 0.10 → 0.02 | 0.99 → 0.98 |
| 0.8 | 1.74 → 0.86 | 0.91 → 0.90 |
| 0.9 | 5.20 → 3.99 | 0.86 → 0.81 |

The method is better but **still not adequate for ρ ≥ 0.8**. This is listed as an open item in the roadmap.

## 6. Pose model I/O, STAND-IN MODELS (`verify_pose_backend.py --contract-only --all`)

- All shape checks pass through the real rtmlib 0.0.16 and onnxruntime 1.29 code path, for YOLOX (1, N, 5),
  RTMPose SimCC (1, 17, 384) / (1, 17, 512), and RTMO (1, N, 5) / (1, N, 17, 3).
- The decoded coordinates land on the expected image pixels, with the letterbox ratio, the half-resolution
  rescale and tiling all accounted for (`tests/test_pose_contract.py`).
- Timings from stand-in models say nothing about the real models.
- Dependency resolution for macOS 14 arm64 works with Python 3.12 and 3.13 (46 wheels) and fails with 3.11
  (numpy 2.5.3).

## 7. Real checkpoints on Apple Silicon (REAL MODELS, NO CLASSROOM DATA)

Source: CI job `real-models-apple-silicon` (manual trigger). Latest run, **all checks PASS**:
https://github.com/RAGHURAMGUNDI/classroom-engagement/actions/runs/48918637679. The full report (`pose_check.json`,
`CHECKSUMS.json`) is attached to that run as the artifact `pose-check-macos-arm64`. It downloads the checkpoints from OpenMMLab, then
runs `verify_pose_backend.py --all` with 10 repeats, reporting the median time. The runner is a **virtual
machine** on Apple Silicon, so real M-series Macs should be faster, and the VM may give CoreML no access to
the GPU or Neural Engine.

**Interface findings, which corrected our own assumptions:**

- RTMPose files have a **dynamic batch dimension**: inputs `[batch, 3, 256, 192]`, outputs
  `[batch, K, 384]` and `[batch, K, 512]`.
- The YOLOX files output `dets [1, N, 5]` and `labels [1, N]`, with NMS inside the file.
- RTMO outputs are **fully symbolic**. The verifier now checks their ranks and also the run-time shapes.
- **The CoreML execution provider crashes on both YOLOX detectors** ("CoreML static output shape and inferred
  shape have different ranks"). The app now loads each model part with a fallback: the detector moves to CPU
  with a warning, while RTMPose and RTMO run on CoreML.
- CoreML keypoints match CPU keypoints to **0.00 px** (10 people, lightweight and balanced; RTMO).

**Speed (median ms):**

| Model | CPU | CoreML (detector falls back to CPU) |
|---|---|---|
| YOLOX-tiny + empty 1280×720 frame (lightweight) | 104 | 133 |
| YOLOX-m + empty frame (balanced) | 1183 | 1093 |
| RTMO-m, whole frame (crowded) | 882 | 533 |
| RTMPose-s, 1 / 10 / 30 / 60 people, rtmlib's per-person loop | 24 / 270 / 832 / 1673 | 13 / 148 / 432 / 891 |
| RTMPose-s, same, **batched** (new) | 24 / 264 / 935 / 1642 | 14 / 122 / 400 / 800 |
| RTMPose-m, 1 / 10 / 30 / 60 people, per-person loop | 68 / 656 / 2157 / 3878 | 23 / 264 / 714 / 1646 |
| RTMPose-m, same, **batched** | 65 / 642 / 2167 / 3859 | 24 / 223 / 706 / 1506 |

Batched results equal the per-person loop (max difference 0.000 px).

**Reading the speed numbers:**

- The keypoint stage grows linearly with the number of people. Batching does not change that on the CPU and
  saves only about 5–18% on CoreML.
- For a 60-student hall on this VM, the lightweight preset needs about 0.9–1.7 s per analysed frame for
  keypoints alone.
- So a large tiered hall will run at **≤ 1 analysed frame per second on a laptop-class machine**. The adaptive
  sampler (F9) already lowers the rate, and large halls should use the C-MInDS GPU server.
- "People found" on the drawn test figures was 0, as expected, because drawings are not people. RTMO returned
  one box on an empty frame. Whether the app's keypoint-confidence filter drops it **has not been checked yet**
  (roadmap, round 2).

**SHA-256 (first 16 hex digits) of the downloaded files**, recorded as trust-on-first-use:

| File | SHA-256 prefix |
|---|---|
| lightweight/det.onnx | ceb11c07298f95c5 |
| lightweight/pose.onnx | 9aeb635b83f86aea |
| balanced/det.onnx | 3dea6513388889f0 |
| balanced/pose.onnx | 5c0a4bf67953e6d2 |
| crowded/pose.onnx | 750d872151ff4652 |

Compare these with the copies on the Mac (`models/CHECKSUMS.json`).

## 8. REAL classroom data

None yet. Next steps:

1. Run `python verify_pose_backend.py --all` on the project's own M-series Mac to get speeds without the VM
   overhead.
2. Accuracy on a public crowded-scene subset, which is round-2 work.
3. After ethics approval, the protocol in `docs/validation_protocol.md`.

---

# Part 2 – Round 2 (branch `dev/round-2-multimodal`, 12 Dec 2026)

Every result in this part is **SIMULATED** or uses **synthetic** signals. No classroom audio or video was recorded
or processed.

## 2.1 Tests

| Suite | Result |
|---|---|
| `python -m pytest -q` | **136 passed** (104 in round 1) |
| New: `test_multimodal.py` (14), `test_strategy.py` (11), `test_reliability.py` (4), `test_dashboard.py` (2, every tab rendered headless), plus a pose-filter test | passed |
| GitHub Actions on the round-2 PR | see the PR checks |

## 2.2 Voice activity detectors on SYNTHETIC speech-like audio

1500 frames, alternating speech and silence; noise at −60 / −45 / −38 dBFS, with speech at −30 dBFS.

| Detector | Precision | Recall |
|---|---|---|
| Energy (with hangover) | 0.87 / 0.87 / 0.90 | 0.99 / 0.98 / 0.97 |
| WebRTC (aggressiveness 2) | 0.94 / 0.93 / 0.93 | 0.99 / 0.97 / 0.93 |
| Silero v6.3 | 0.00 | 0.00 |

The Silero result is **not** a weakness of Silero. A real-speech model does not respond to a synthetic harmonic
signal, so synthetic tests cannot validate it. A real-speech benchmark is a roadmap item.

## 2.3 Multimodal phase inference, SIMULATED

Setup: 8 lessons × 30 min, random lesson plans, leave-one-session-out. Full table in `docs/multimodal_results.md`.

| Condition | Accuracy | Macro-F1 | κ (95% CI over sessions) |
|---|---|---|---|
| Existing vision rules (round 1) | 0.783 | 0.661 | 0.717 |
| Vision only (fitted) | 0.754 | 0.584 | 0.668 (0.54–0.82) |
| Audio only (fitted) | 0.950 | 0.769 | 0.933 (0.89–0.97) |
| **Vision + audio** | **0.958** | **0.849** | **0.944 (0.90–0.98)** |
| … no temporal smoothing | 0.908 | 0.796 | 0.878 |
| … zero-shot prior parameters | 0.892 | 0.779 | 0.859 |
| … audio SNR 8 dB | 0.838 | 0.731 | 0.782 |
| … ~50% audio dropout (automatic fallback) | 0.912 | 0.729 | 0.882 |
| … room microphone only | 0.879 | 0.757 | 0.838 |
| Single-feature ablations (instructor %, class %, turns, movement, head lowered) | 0.958–0.967 | 0.845–0.858 | 0.944–0.956 |

What this shows, and what it does not:

- **Absolute numbers are optimistic by construction.** The simulator's speech patterns per phase are the same
  assumptions as the priors.
- **The informative parts are the differences between rows:**
  - audio helps where vision is ambiguous (heads-up discussion);
  - smoothing matters;
  - low SNR and dropout degrade gracefully towards vision-only;
  - a room microphone alone is clearly worse than with the instructor lapel microphone.
- No single audio feature is critical (they are redundant in the simulator).
- **Transition minutes** are mostly missed (2 of 9).
- Instructor events add nothing here, because the simulator only marks slide changes.

## 2.4 Teaching-strategy statistics, SYNTHETIC (`validate_strategy.py --reps 200`)

Setup: AR(1) noise with ρ = 0.8 per 5 s bin and noise SD 0.05; 12 events. Responses injected with a 10 s delay,
+0.12, a 20 s plateau and a 15 s decay.

| Check | Result | Target |
|---|---|---|
| Latency (median) | 10 s, found in 100% | 10 s |
| Peak magnitude (median) | 0.129 | 0.12 |
| Recovery found | 98.5% | – |
| 95% CI coverage of Δ | 0.965 | 0.95 |
| Power (response detected vs context-matched baseline) | 100% | – |
| False positives, no effect: context-matched test | **0.04** | 0.05 |
| False positives, no effect: CI excludes 0 | **0.055** | 0.05 |
| False positives, no effect: naive test treating bins as independent | 0.305 | 0.05 |
| Spurious "latency found", no effect (with detection gate) | 0.04 | – |
| Overlapping events (4 clusters): app's interval | 0.985 | 0.95 |
| Overlapping events (4 clusters): cluster bootstrap | 0.825 | 0.95 |

Before the fixes described in CLAUDE_RESPONSE.md C2:
- the CI excluded 0 in 10% of no-effect runs;
- a spurious latency appeared in 37.5% of them;
- the simulated slide-change response was missed (p = 0.98) because of the 90 s effect window.

## 2.5 A/V synchronisation, SIMULATED (`estimate_av_sync.py --simulate`)

| True offset, drift | Estimated |
|---|---|
| +1.300 s, +120 ppm | +1.320 s, +122.2 ppm |
| −0.700 s, −60 ppm | −0.696 s, −56.6 ppm (claps located to one 32 ms frame) |

The automatic cross-correlation method recovered a 1.5 s / 200 ppm clock to < 0.6 s at minute 33
(`test_av_sync_from_events_and_automatic`).

## 2.6 Real checkpoints on Apple Silicon, rerun on this branch (REAL MODELS, NO CLASSROOM DATA)

CI job `real-models-apple-silicon`, run 48950349225, **all checks pass**.

- With the new low-score filter, the real RTMO checkpoint now returns **0 people on an empty frame**. Before the
  filter it returned 1.
- The CoreML provider still fails on the YOLOX detectors, and the CPU fallback works as designed.

## 2.7 Real classroom data

None. The multimodal and teaching-strategy features need audio approval and instructor consent before any real
test. The protocol is in `docs/validation_protocol.md` §6b.


# Part 3 – Round 3 (`dev/round-3-review`)

## 3.1 Tests
150 passed (was 141 before R1-02..R1-08). New: `test_indicator_gating.py` (5), change-point gap and autocorrelation tests (2), per-session consent audit (1), offline preflight / monitor / guard cleanup (6).

## 3.2 Change points under autocorrelated noise, SIMULATED (100 series per row, 0.15 step)

| AR ρ | False changes per series, old | Detection, old | False, new (strength 2.5) | Detection, new |
|---|---|---|---|---|
| 0.0 | – | – | 0.00 | 1.00 |
| 0.6 | – | – | 0.00 | 0.96 |
| 0.8 | 0.86 | 0.90 | 0.19 | 0.81 |
| 0.9 | 3.99 | 0.81 | 1.19 | 0.65 |

With strength 3.0: 0.05 / 0.60 at ρ = 0.8 and 0.46 / 0.43 at ρ = 0.9. Synthetic data only; real lecture noise has not been measured.

## 3.3 Real data
None. No real classroom footage, public benchmark clips or project-Mac / C-MInDS timings yet (R1-06, deferred).

# Part 4 – Round 5: REAL FOOTAGE benchmark

Everything in this part used real research footage and the real models; nothing is simulated except where a
condition is labelled SIMULATED (network impairments, calibration noise). Numbers and charts are in
`docs/REAL_WORLD_MULTICAMERA_BENCHMARK.md`; the raw aggregates are in `docs/benchmark_results/`.

Tests: 167 passed.
