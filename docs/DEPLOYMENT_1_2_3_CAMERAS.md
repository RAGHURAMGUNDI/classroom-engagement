# Deployment benchmark: 1, 2 and 3 cameras (round 6)

**Branch:** `dev/round-6-deployable-cameras`. Not merged.

**Context.** IIT Bombay classrooms have 1–2 CCTV cameras, and at most 3 in large halls. This round re-evaluates
the system for exactly those configurations. The 7-camera results in `REAL_WORLD_MULTICAMERA_BENCHMARK.md` stay as
a **research reference only**.

**Architecture:** `docs/deployment_architecture.md`.

**Evaluation code:** `benchmarks/deploy_eval.py`.

**Results:**
- raw: `docs/benchmark_results/deploy_*.json`;
- chart: `docs/benchmark_figures/deploy_f1_by_cameras.png`.

## How this was measured

- **Footage and models.** REAL FOOTAGE with REAL MODELS: YOLOX, RTMPose and RTMO through the app's own code, on a
  4-core CPU. No GPU and no synthetic data.
- **Combinations.** Every combination of 1, 2 and 3 cameras was evaluated: WILDTRACK has 7 + 21 + 35; the CITIC
  hall has its 2 cameras plus the pair.
- **Inference variants:**
  - lightweight, balanced and crowded (RTMO);
  - **lightweight+tiles and crowded+tiles.** Tiles means the full frame plus 2×2 overlapping tiles, i.e.
    higher-resolution inference for small, distant people.
- **Held-out evaluation.** Every tuned setting is fitted on a development split only and reported on a separate
  test split. Tuned settings are the per-camera score threshold, per-camera position uncertainty, per-camera
  fusion weight and the single-view support threshold.
  - WILDTRACK: first half of the sequence (dev) / second half (test).
  - CITIC: capture 1 (dev) / captures 2–3 (test).
- **Fusion modes compared:**
  - **default:** the app's existing fusion, with the default position uncertainty;
  - **adaptive:** the new `adaptive_fuse`, with camera-specific confidence weighting, per-camera thresholds and
    per-camera position uncertainty.
- **Single camera.** With one camera the system runs without fusion. Its numbers are from the default mode.

![F1 by number of cameras](benchmark_figures/deploy_f1_by_cameras.png)

## Results

### Real CCTV entrance hall (CITIC-MTMC: Dahua + AXIS)

**Split.** Settings were tuned on capture 1 (dev); results are on captures 2–3 (test).

Each cell gives precision / recall / F1, then head-count MAE, then inference latency per analysed time step (cameras processed one after another on one CPU).

| Variant | 1 camera, Dahua (best) | 1 camera, AXIS | 2 cameras, default fusion | 2 cameras, adaptive fusion | Occlusion recovery (2 cameras, adaptive) |
|---|---|---|---|---|---|
| balanced | 0.80 / 0.80 / **0.80**; MAE 0.12; 237 ms | 0.63 / 0.50 / **0.55**; MAE 0.25; 251 ms | 0.69 / 0.97 / **0.81**; MAE 0.18; 488 ms | 0.89 / 0.78 / **0.83**; MAE 0.09; 488 ms | 0.53 |
| crowded | 0.92 / 0.42 / **0.58**; MAE 0.22; 161 ms | 0.66 / 0.30 / **0.41**; MAE 0.30; 158 ms | 0.74 / 0.59 / **0.66**; MAE 0.21; 319 ms | 0.76 / 0.58 / **0.66**; MAE 0.20; 319 ms | 0.30 |
| crowded+tiles | 0.94 / 0.57 / **0.71**; MAE 0.16; 998 ms | 0.59 / 0.45 / **0.51**; MAE 0.27; 975 ms | 0.69 / 0.84 / **0.76**; MAE 0.21; 1973 ms | 0.75 / 0.81 / **0.78**; MAE 0.15; 1973 ms | 0.64 |
| lightweight | 0.90 / 0.70 / **0.79**; MAE 0.13; 33 ms | 0.62 / 0.49 / **0.55**; MAE 0.25; 33 ms | 0.71 / 0.95 / **0.82**; MAE 0.17; 66 ms | 0.91 / 0.72 / **0.80**; MAE 0.12; 66 ms | 0.37 |
| lightweight+tiles | 0.70 / 0.78 / **0.74**; MAE 0.19; 154 ms | 0.52 / 0.50 / **0.51**; MAE 0.30; 152 ms | 0.58 / 0.98 / **0.73**; MAE 0.30; 306 ms | 0.79 / 0.72 / **0.75**; MAE 0.15; 306 ms | 0.51 |

**Coverage of the hall** (from the dataset's camera visibility polygons):

| Cameras | Share of the hall covered |
|---|---|
| Dahua alone | 1.00 |
| AXIS alone | 0.55 |
| Both | 1.00 |

### WILDTRACK: every 1-, 2- and 3-camera combination

**Scope.** All 7 single cameras, 21 pairs and 35 triples. Settings were tuned on the first half of the sequence; results are on the second half.

Each row is the mean over all combinations of that size, with default fusion. Distant and occluded columns are recall for those groups; latency is inference per analysed time step, plus fusion time.

| Variant | Cameras | Precision | Recall | F1 | Count MAE | Coverage | Occlusion recovery | Distant (>16 m) | Hidden in every view | Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| balanced | 1 | 0.38 | 0.23 | **0.28** | 9.39 | 0.69 | – | 0.06 | 0.25 | 638 + 0.4 |
| balanced | 2 | 0.32 | 0.32 | **0.32** | 4.66 | 0.89 | 0.16 | 0.05 | 0.23 | 1276 + 4.7 |
| balanced | 3 | 0.29 | 0.37 | **0.32** | 6.94 | 0.96 | 0.26 | 0.04 | 0.23 | 1913 + 12.7 |
| crowded | 1 | 0.53 | 0.13 | **0.21** | 17.96 | 0.69 | – | 0.00 | 0.08 | 276 + 0.1 |
| crowded | 2 | 0.53 | 0.24 | **0.32** | 13.19 | 0.89 | 0.15 | 0.00 | 0.08 | 552 + 0.4 |
| crowded | 3 | 0.51 | 0.32 | **0.39** | 9.28 | 0.96 | 0.26 | 0.00 | 0.09 | 828 + 0.8 |
| crowded+tiles | 1 | 0.48 | 0.19 | **0.27** | 14.67 | 0.69 | – | 0.03 | 0.14 | 969 + 0.2 |
| crowded+tiles | 2 | 0.45 | 0.29 | **0.35** | 8.63 | 0.89 | 0.17 | 0.02 | 0.13 | 1938 + 1.1 |
| crowded+tiles | 3 | 0.43 | 0.36 | **0.39** | 5.02 | 0.96 | 0.27 | 0.01 | 0.13 | 2907 + 2.7 |
| lightweight | 1 | 0.43 | 0.21 | **0.28** | 12.37 | 0.69 | – | 0.05 | 0.17 | 205 + 0.2 |
| lightweight | 2 | 0.39 | 0.30 | **0.34** | 5.66 | 0.89 | 0.17 | 0.03 | 0.18 | 410 + 1.8 |
| lightweight | 3 | 0.37 | 0.36 | **0.36** | 3.22 | 0.96 | 0.26 | 0.02 | 0.17 | 616 + 4.6 |
| lightweight+tiles | 1 | 0.35 | 0.21 | **0.26** | 9.53 | 0.69 | – | 0.06 | 0.22 | 202 + 0.4 |
| lightweight+tiles | 2 | 0.30 | 0.30 | **0.30** | 4.22 | 0.89 | 0.16 | 0.04 | 0.21 | 404 + 4.3 |
| lightweight+tiles | 3 | 0.28 | 0.35 | **0.31** | 6.48 | 0.96 | 0.25 | 0.04 | 0.21 | 605 + 11.6 |

**Adaptive vs default fusion on WILDTRACK**, held-out F1 and head-count MAE:

| Variant | 2 cameras: default → adaptive | 3 cameras: default → adaptive |
|---|---|---|
| balanced | F1 0.32 → 0.31; MAE 4.66 → 7.03 | F1 0.32 → 0.33; MAE 6.94 → 4.39 |
| crowded | F1 0.32 → 0.31; MAE 13.19 → 14.19 | F1 0.39 → 0.37; MAE 9.28 → 11.22 |
| crowded+tiles | F1 0.35 → 0.34; MAE 8.63 → 10.66 | F1 0.39 → 0.37; MAE 5.02 → 7.99 |
| lightweight | F1 0.34 → 0.32; MAE 5.66 → 8.41 | F1 0.36 → 0.35; MAE 3.22 → 5.71 |
| lightweight+tiles | F1 0.30 → 0.29; MAE 4.22 → 5.19 | F1 0.31 → 0.30; MAE 6.48 → 3.36 |

## What the results say

1. **One camera works on its own, but sees only part of the room.**
   - On real CCTV, the best-placed camera (Dahua HallWide) reaches F1 0.79–0.80 (lightweight, balanced), with a
     head-count error of about 0.12 people. The other camera (AXIS) reaches only 0.41–0.55.
   - In WILDTRACK, one camera covers 69 % of the people on average.
   - **Placement of the single camera matters more than the model.**
2. **Two cameras are the right primary configuration.**
   - On real CCTV, two cameras (the better of default and adaptive fusion) beat the best single camera for every
     variant, and default fusion found 95–97 % of people.
   - In WILDTRACK, two cameras raise average coverage from 69 % to 89 % and F1 by 0.04–0.11.
   - **Adaptive fusion** helped on real CCTV with the balanced, crowded+tiles and lightweight+tiles variants: it
     roughly halved the head-count error (balanced 0.18 → 0.09) and raised precision (0.69 → 0.89). It cost some
     recall, and was slightly worse than default with plain lightweight (F1 0.82 → 0.80).
   - **In WILDTRACK, adaptive fusion did not beat default on held-out F1.** Its settings, fitted on the first half,
     did not transfer to the second half, where the crowd distribution differs.
   - **So adaptive fusion should be fitted per room on that room's own development footage** (the staged test),
     and kept only if it wins there. The code supports both modes.
3. **Three cameras help in large spaces, with diminishing returns.**
   - In WILDTRACK, three cameras raise coverage to 96 %, and F1 to 0.31–0.39, the best of the 1–3 camera
     configurations.
   - The head-count error is lowest with three cameras: 3.2 for lightweight and 5.0 for crowded+tiles, against
     9–18 with one camera.
4. **Tiling (higher-resolution inference) helps RTMO, not the lightweight model.**
   - crowded+tiles raised single-camera F1 on real CCTV from 0.58 to 0.71, and the 2-camera result from 0.66 to
     0.76–0.78. In WILDTRACK it raised recall of hidden people from 0.08 to 0.14 (one camera, default fusion).
   - The cost is about 5–6× the inference time (about 1 s per camera image on CPU).
   - lightweight+tiles did *not* improve on lightweight. Its extra tile detections added more false positives than
     true finds.
5. **Distant and hidden people remain the hardest cases.**
   - In WILDTRACK (people standing outdoors), recall of people more than 16 m from every camera stays below 0.07
     in all configurations. Recall of people hidden in every view stays at 0.08–0.25.
   - More cameras raise *coverage*, but do not fix *distant* detection. That needs cameras closer to the back rows,
     or tiling on a GPU.
6. **The best placement is not just "maximum angle difference".**
   - In WILDTRACK, the angle between two cameras' viewing directions barely predicts the 2-camera F1 (correlation
     −0.1 to −0.3).
   - The best held-out pairs always included the one camera with a close, clear view of the densest area (IDIAP3).
   - The placement picked on the development half was not the best on the test half, because the crowd moved
     between halves. Placement should therefore be judged by which camera sees the densest rows clearly, and
     confirmed in each room.
7. **Cost of fusion is small, cost of models is not.**
   - Fusing 2–3 cameras takes 0.1–10 ms.
   - Inference per analysed time step with 2 cameras: about 66 ms (lightweight), about 320 ms (crowded), about
     490 ms (balanced) and about 2 s (crowded+tiles) on CPU.
   - The earlier live-RTSP runs (round 5) showed lightweight sustains 2 fps on 3–4 streams on this CPU. Tiled RTMO
     on 2–3 cameras needs a GPU, which has not been measured.

## Recommended configuration for IIT Bombay rooms (no new hardware)

| Room | Cameras | Model | Fusion | Notes |
|---|---|---|---|---|
| Small or medium classroom | 1 (existing) | lightweight on CPU | none | Use the camera with the clearest view of the most rows. |
| Typical classroom | **2 (existing)** | lightweight on CPU; crowded+tiles if a GPU is available | default; adaptive only if it wins on that room's staged-test footage | Prefer the pair where one camera sees the dense rows up close. |
| Large lecture hall | 3 (maximum) | lightweight on CPU, or crowded+tiles on GPU | as above | The third camera mainly adds coverage of rows the others miss. |

## Limits and pending work

- **No seated students or desks.** None of the accessible datasets has seated students in dense rows with
  annotations. Performance on seated and densely occupied rows is **not measured**. The app's seated floor-point
  rule (shoulders + 1.6 shoulder widths) is untested on real footage. The IIT Bombay staged test with consenting
  volunteers (`docs/multicamera_test_plan.md`) is the way to measure it, and to fit each room's camera settings.
- **Small CITIC ground truth.** It has 2 participants, with interpolated positions, matched within 1.0 m.
- **WILDTRACK is outdoor and crowded,** with standing people matched within 0.5 m. Its absolute numbers are low
  for that reason. Use it for relative comparisons, not as an expected classroom accuracy.
- **GPU / C-MInDS not measured.**
- **Live-reader lag is still open** (round 5, §10).
