# Real-world multi-camera benchmark (round 5)

**Branch:** `dev/round-5-real-benchmark`. Not merged.
**Run on:** 13 December 2026, GitHub-hosted CPU runners. The workflow is `ci.yml`, with inputs
`real_benchmark`, `wildtrack_benchmark`, `rtsp_benchmark` and `citic_benchmark`.
**Reproduce:** `benchmarks/README.md`. The raw aggregate JSON is in `docs/benchmark_results/`; charts are in
`docs/benchmark_figures/`.

## Summary for the supervisor

- **Fusion clearly increases coverage.** In WILDTRACK, one camera sees 64 % of the people present. Two cameras
  see 86 %, three 95 %, four 98 %, and six or more see 100 %. These figures come from the ground truth, so they
  do not depend on any model.
- **With the one-stage RTMO model (`crowded`), fusion turns that coverage into detections.**
  - Recall of people's floor positions rises from 0.11 (one camera, mean) to 0.47 (seven cameras).
  - F1 rises from 0.18 to 0.47.
  - The per-frame head-count error falls from 18.8 to 2.9 people (about 24 people per frame on average).
  - Fusing all cameras recovers 32–54 % of the people a single camera missed, and 33–56 % of those who were
    heavily occluded.
- **With the two-stage models (`lightweight`, `balanced`), fusion raises recall but also double counts.** At the
  app's default fusion gate, precision falls as cameras are added, and the 7-camera head count is too high: by
  9.6 people with lightweight, 17.9 with balanced. On the indoor EPFL sequence, a sensitivity analysis shows the
  cause. The gate assumes about 4–5 px of foot-point error, which is too strict for real footage. At 16 px,
  4-camera fusion counts to within 0.12 people (RTMO), against 0.60 for the best single camera.
  **The gate must be set from measured calibration and foot-point error before deployment.**
- **Distance and occlusion are the main weaknesses of a single camera.**
  - Balanced finds 86 % of people under 8 m away and 63 % beyond 16 m.
  - It finds 88 % of people who are mostly visible, but only 38 % of those more than half hidden.
  - RTMO at 640 px input finds almost no one beyond 16 m (1.5 %).
- **Computing cost on a 4-core CPU without GPU:**
  - One 1920×1080 image with about 15 people takes 207 ms (lightweight), 299 ms (crowded) or 956 ms (balanced).
  - Fusing 7 cameras with about 140 detections takes about 34 ms in Python.
  - In live replay, the app sustains its 2 frames-per-second target on up to 4 low-resolution streams with
    lightweight. With balanced, it keeps up on only 1–2 streams and falls behind live at 3 or more.
- **On real CCTV (CITIC, Dahua + AXIS)**, fusing the two overlapping hall cameras raises recall from 0.71–0.80
  (the better single camera) to **0.95–0.97** with lightweight or balanced. F1 rises from 0.80–0.81 to 0.82,
  because the AXIS view adds false detections.
- **Real footage exposed four defects; three are fixed.**
  - Fixed: a numeric overflow that crashed live sessions.
  - Fixed: a lag-search crash with many cameras.
  - Fixed: outages being recorded as 0 s.
  - Open: the live reader falls behind when inference is slow.
- **Not measured:** GPU and C-MInDS performance, and classroom-behaviour recognition. No accessible dataset has
  compatible labels for the latter. Nothing in this report measures attention or engagement.

## 1. Research question

How much does multi-camera fusion improve person detection, occlusion recovery and spatial coverage compared with
single-camera processing, and what does it cost to compute?

## 2. What is real and what is not

| Label | Meaning in this report |
|---|---|
| **REAL FOOTAGE** | Frames from published research recordings, processed by the real pretrained models (YOLOX, RTMPose, RTMO via ONNX Runtime) through the app's own pose backend and fusion code. |
| **SIMULATED CONDITION** | A real-footage run with an artificial condition added on top: network delay, packet loss or a camera disconnect (`tc netem`, stopping a stream), or noise added to the calibration points. |
| **PENDING** | Planned and not executed; no number is given. |

- No synthetic skeletons, stand-in models or simulator output are used anywhere in this report.
- No classroom footage from IIT Bombay or any other school was accessed.
- No video, image, keypoint or per-person record is committed to Git. The runs upload only aggregate JSON and the
  charts in `docs/benchmark_figures/`.

## 3. Datasets: access and permission checks

| Dataset | Setting | Access / licence (checked 13 Dec 2026) | Used? | Why |
|---|---|---|---|---|
| **CITIC-MTMC** (GTEC-UDC, Zenodo 10.5281/zenodo.17511785) | Indoor research building. 5 real CCTV cameras (Dahua 1280×720, AXIS 720×576, ieGeek 1920×1080), retimed to 25 fps. 2 adult participants. | **CC BY-NC-SA 4.0** (non-commercial research allowed). Public download. | **Yes** | Real surveillance cameras. The entrance hall has 2 overlapping cameras (Dahua + AXIS) with calibration and ground-truth floor positions. |
| **EPFL Laboratory, 6 people** (CVLab, POM dataset page) | Indoor lab. 4 cameras, 360×288, 25 fps. 6 adult lab members. | Page: "copyrighted by CVLab–EPFL and may be used for research purposes". Cite Fleuret et al., TPAMI 2008. | **Yes** | Indoor and synchronised. Floor homography per camera and per-frame occupancy ground truth. |
| **WILDTRACK** (EPFL / ETH) | Outdoor plaza. 7 calibrated HD cameras (1920×1080). About 20 adults per frame. | Public download; the page states **no licence or terms**. Widely used in research (Chavdarova et al., CVPR 2018). Used for research benchmarking only, with aggregate numbers only. | **Yes** | The only accessible set with 7 overlapping calibrated views and per-view boxes, so fusion can be measured as cameras are added. **Not a classroom.** |
| Harvard dbCI | University lecture hall, 6 cameras | Not downloadable: analysis only on Harvard's servers, after human-subjects ethics training and approval from Harvard's institutional review board. | No | Access blocked by design. |
| Brazilian multicamera classroom (Sensors 26:6608, 2026) | University classrooms, 4 cameras, students aged 18–45 | Data availability statement: "not publicly available, due to student privacy concerns". | No | Not released. |
| SCB-Dataset | Classroom images, mostly K-12 | No open licence ("all rights reserved", no copying without permission); non-commercial research only; mostly minors. | No | Licence unclear, and minors (adult footage was prioritised). |
| OUC-CGE (OSF brd2c) | Group classroom videos | **CC BY 4.0**, public. About 31 GB of archives in high / mid / low folders. | No | Its labels are only group "engagement level". There are no person boxes or counts, so detection, counting or fusion cannot be scored. The app also deliberately does not infer engagement. |
| MEVA (mevadata.org) | Indoor and outdoor, overlapping and non-overlapping cameras | **CC BY 4.0**, AWS public bucket, 516 GB. KRTD camera models; person boxes in MEVID. | **PENDING** | Needs a curated subset of overlapping indoor views and alignment of MEVID boxes. Not done in this round. |

## 4. Method

**Models.** These are the app's three presets, unchanged, run through `ceapp.pose.RTMLibPose` on the CPU:

| Preset | Models | Input size |
|---|---|---|
| lightweight | YOLOX-tiny + RTMPose-s | 416 |
| balanced | YOLOX-m + RTMPose-m | 640 |
| crowded | RTMO-m (one stage) | 640 |

**Detections.**

- A person's box is taken from their keypoints, because the app stores keypoints, not detector boxes.
- A person's floor point is the mid-ankle point, or the box bottom if the ankles are not confident.
- The app's own seated floor-point rule is *not* used, because the people in these datasets stand and walk.

**Fusion.**

- This is the app's `ceapp.research.fusion.fuse`, unchanged.
- Each detection is projected to the floor with the dataset's calibration.
- Detections from different cameras are matched by Mahalanobis distance. Each detection's uncertainty comes from
  pixel error propagated through the camera's homography. Matching is one-to-one per camera.

**Scoring.**

- **Single view (WILDTRACK):** predicted boxes are matched to the ground-truth boxes of that view at IoU ≥ 0.5 and
  ≥ 0.3. People outside the annotated area are ignored, since they have no annotation.
- **Floor plane:** fused positions are matched to ground-truth positions within 0.5 m (WILDTRACK, EPFL) or 1.0 m
  (CITIC, whose ground truth is interpolated between floor waypoints).
- **Metrics:**
  - precision, recall and F1;
  - MODA = 1 − (misses + false positives) / ground-truth count;
  - head-count MAE and RMSE per frame;
  - duplicates: extra detections within the radius of a person who is already matched;
  - occlusion recovery: people a camera's view contains but that camera missed, who are found once all cameras
    are fused.
- **Camera combinations:** for k cameras, every one of the C(n, k) subsets is evaluated. The report gives the mean
  and the best-to-worst range.

**Live CCTV simulation.**

- Each recording is published as an RTSP stream at its original frame rate (`ffmpeg -re` → MediaMTX).
- The unchanged app (`ceapp.pipeline.run`) connects to the streams through the runner's private LAN address, so
  the app's camera allowlist and offline guard stay active.
- **Measured:** frames analysed per second, per-step latency (mean and p95), CPU, memory, and lag behind live. Lag
  is wall-clock time minus frames read ÷ source fps; if the app reads slower than the stream, the lag grows.
- **Impairments, each a SIMULATED CONDITION:** 200 ms ± 50 ms delay and 5 % packet loss on the loopback interface,
  and one camera stopped for 20 s and then restarted.

**Hardware.** GitHub-hosted Ubuntu 24.04 runners, CPU only, no GPU. The exact CPU model and versions recorded by
each run are given in §7–§9. **GPU and C-MInDS performance were not measured** and are not extrapolated.

## 5. WILDTRACK: single camera vs fusion (REAL FOOTAGE)

The run used 200 annotated time steps (every second annotated frame, 2 fps) × 7 cameras = 1,400 images per
preset, at 1920×1080. There are about 24 people per time step (13–40), and about 15 visible in each camera view.
The calibration check found that ground-truth floor positions, projected into each view, land a median of 6.6 px
(p90 22.9 px) from the bottom of the ground-truth box.

### 5.1 One camera on its own (per-view boxes)

| Preset | Precision / recall / F1 (IoU ≥ 0.5) | F1 (IoU ≥ 0.3) | Count MAE per view (bias) |
|---|---|---|---|
| lightweight | 0.74 / 0.56 / 0.64 | 0.69 | 5.6 (−3.7) |
| balanced | 0.68 / 0.67 / 0.67 | 0.75 | 4.6 (−0.3) |
| crowded (RTMO) | 0.84 / 0.28 / 0.43 | 0.46 | 10.2 (−10.1) |

**Front vs back, and occlusion.** Recall at IoU ≥ 0.3. Distance from the camera stands in for front and back rows.

| Preset | < 8 m | 8–16 m | > 16 m | Mostly visible | More than half hidden | Cut off at the frame edge |
|---|---|---|---|---|---|---|
| lightweight | 0.84 | 0.73 | 0.41 | 0.77 | 0.20 | 0.47 |
| balanced | 0.86 | 0.81 | 0.63 | 0.88 | 0.38 | 0.54 |
| crowded | 0.75 | 0.45 | 0.01 | 0.41 | 0.05 | 0.17 |

Number of ground-truth person-views in each group: 2,949 / 9,374 / 8,992 by distance, and 15,288 / 6,027 by
occlusion.

### 5.2 Fusion as cameras are added (floor positions within 0.5 m)

Each cell is the mean over **all** camera combinations of that size.

| Preset | Cameras | Recall | Precision | F1 | Head-count MAE per frame | Duplicates per 100 people |
|---|---|---|---|---|---|---|
| lightweight | 1 | 0.18 | 0.39 | 0.24 | 13.2 | 0.5 |
| lightweight | 2 | 0.27 | 0.36 | 0.31 | 6.5 | 1.0 |
| lightweight | 4 | 0.37 | 0.34 | 0.35 | 4.0 | 1.6 |
| lightweight | 7 | 0.45 | 0.32 | 0.38 | 9.6 | 2.3 |
| balanced | 1 | 0.19 | 0.35 | 0.24 | 10.3 | 0.4 |
| balanced | 2 | 0.28 | 0.30 | 0.29 | 4.8 | 0.9 |
| balanced | 4 | 0.37 | 0.26 | 0.31 | 9.8 | 1.6 |
| balanced | 7 | 0.42 | 0.24 | 0.30 | 17.9 | 2.3 |
| **crowded** | 1 | 0.11 | 0.52 | 0.18 | 18.8 | 0.1 |
| **crowded** | 2 | 0.20 | 0.52 | 0.29 | 14.5 | 0.3 |
| **crowded** | 4 | 0.34 | 0.49 | 0.40 | 7.8 | 0.6 |
| **crowded** | 7 | **0.47** | **0.47** | **0.47** | **2.9** | 1.1 |

![Detection vs cameras](benchmark_figures/wt_detection_vs_cameras.png)
![Head-count error vs cameras](benchmark_figures/wt_count_mae_vs_cameras.png)

**How to read this table.**

- **The 0.5 m radius is strict for this method.** The floor point comes from the ankle keypoints of a model that
  was never trained on this camera geometry.
- **At 1.0 m, fusing 7 cameras gives:**
  - recall 0.73–0.75 for all presets;
  - F1 0.54 (balanced), 0.63 (lightweight) and 0.73 (crowded);
  - MODA 0.46 for crowded.
- **Single-camera floor recall is lower than per-view box recall.** Floor recall is 0.11–0.19 at 0.5 m, against a
  box recall of 0.28–0.67. Most of the gap is localisation error on the floor, not missed people.
- **Precision falls with more cameras for the two-stage presets.** Each added camera adds its false positives, and
  the fusion gate (5 px) is too tight to merge some true duplicates.

### 5.3 Coverage, from the ground truth only

Share of annotated people visible in at least one camera of the set:

| Cameras | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Mean over combinations | 0.64 | 0.86 | 0.95 | 0.98 | 1.00 | 1.00 | 1.00 |

![Coverage maps](benchmark_figures/wt_coverage_maps.png)

### 5.4 Occlusion recovery

People that a camera's view contains, that the camera missed, and that fusing all 7 cameras found:

| Preset | Recovered (range across the 7 cameras) | Pooled | Of those more than half hidden |
|---|---|---|---|
| lightweight | 35–59 % | 48 % | 41–62 % |
| balanced | 30–62 % | 45 % | 31–64 % |
| crowded | 32–54 % | 47 % | 33–56 % |

![Occlusion recovery](benchmark_figures/wt_occlusion_recovery.png)

### 5.5 Robustness

All values are for 7-camera fusion, as F1 at 0.5 m.

**Calibration error.** Each camera's floor homography is refitted from 8 points with Gaussian pixel noise added.
The noise is a SIMULATED CONDITION on top of real detections.

| Noise (px SD) | 0 | 2 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|---|
| crowded | 0.47 | 0.45 | 0.48 | 0.33 | 0.28 | 0.17 |
| balanced | 0.30 | 0.27 | 0.31 | 0.23 | 0.20 | 0.14 |

**Synchronisation error.** Four of the seven cameras are shifted later in time. The people in WILDTRACK walk.

| Offset (s) | 0 | 1 | 2 | 4 |
|---|---|---|---|---|
| crowded | 0.47 | 0.43 | 0.41 | 0.40 |

**One camera unavailable** (6 of 7 cameras fused): F1 0.41–0.48 for crowded, against 0.47 with all 7. Losing one
camera costs at most about 0.06 F1.

![Calibration error](benchmark_figures/wt_calibration_error.png)

## 6. EPFL Laboratory: indoor, 4 cameras (REAL FOOTAGE)

- **Frames used:** 119 annotated frames (every 25th frame; the header says so) × 4 cameras × 3 presets. On average
  4.0 people were present per annotated frame.
- **Floor-position accuracy is not reported.** The ground-truth file gives grid cells without documenting the grid.
  The best of the conventions tried still left a 0.87 m median residual between detections and ground truth, so
  floor-position accuracy is withheld.
- **What is reported:** head-count accuracy. It needs only the number of people present, which the file gives,
  and the cameras' shared floor coordinates.

| Preset | 1 camera (mean) | 2 cameras | 3 cameras | 4 cameras |
|---|---|---|---|---|
| lightweight | 0.60 | 1.22 | 2.03 | 2.49 |
| balanced | 0.56 | 1.22 | 1.98 | 2.41 |
| crowded | 0.94 | **0.52** | 0.79 | 0.91 |

*Head-count MAE per frame, at the app's default fusion gate (4 px).*

**Fusion gate sensitivity** (4 cameras; head-count MAE; best single camera in brackets). This is a sensitivity
analysis on the same data. It shows what drives the error and is **not** a tuned result.

| Gate (px) | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| lightweight (0.26) | 7.27 | 2.49 | 1.04 | 0.26 | 0.18 |
| balanced (0.21) | 7.17 | 2.41 | 0.99 | 0.33 | 0.23 |
| crowded (0.60) | 4.89 | 0.91 | 0.28 | **0.12** | 0.16 |

![EPFL head counts](benchmark_figures/epfl_count_and_gate.png)

## 7. Live CCTV simulation over RTSP (REAL FOOTAGE; network impairments are SIMULATED CONDITIONS)

The source was the EPFL Laboratory recordings (360×288, 25 fps), each published as its own RTSP stream at the
original rate. The unchanged app ran for 60 s per configuration, with a target of 2 analysed frames per second per
camera. Six and eight cameras repeat the four real streams, so those rows are a load test.

Each cell gives two runs: run A on an Intel Xeon 6975P-C and run B on an AMD EPYC 9V74. Both had 4 vCPUs and
16 GB, and the runners are assigned at random. Lag is how far behind live the app is at the end of the run; about
60 s means it effectively stalled.

| Preset | Cameras | Analysed fps per camera (A / B) | Latency per step, mean ms (A / B) | Lag at end, s (A / B) | Peak memory, MB |
|---|---|---|---|---|---|
| lightweight | 1 | 2.13 / 1.94 | 160 / 215 | 0 / 0 | 364 |
| lightweight | 4 | 1.90 / 1.00 | 341 / 548 | 0 / 0 | 383 |
| lightweight | 8 | 1.39 / 0.84 | 404 / 1,099 | 0 / 49 | 397 |
| balanced | 1 | 1.92 / 0.98 | 307 / 550 | 0 / 0 | 576 |
| balanced | 2 | 0.98 / 0.78 | 638 / 1,208 | 0 / 58 | 654 |
| balanced | 4 | 0.68 / 0.39 | 1,275 / 2,542 | 61 / 60 | 646 |
| crowded | 1 | 1.92 / 1.92 | 200 / 352 | 0 / 0 | 431 |
| crowded | 4 | 0.74 / 0.69 | 1,102 / 1,447 | 25 / 59 | 447 |

**Maximum analysis rate on one stream, without frame skipping:** 4.3 fps (lightweight), 3.1–3.5 fps (crowded) and
2.3 fps (balanced) on run A.

**Largest number of streams kept at the 2 fps target with no lag** (360×288 streams, this CPU):

- lightweight: 3–4 on run A, 2 on run B;
- balanced and crowded: 1.

**Impairments** (lightweight, 4 cameras, run A):

- **200 ms ± 50 ms delay:** 1.52 fps per camera, no lag.
- **5 % packet loss:** 1.82 fps, no lag.
- **One camera stopped for 20 s and then restarted:** the session continued and the camera reconnected. The app
  received no frames from that camera for 405 reads. Before the fix in §10 the outage was recorded as 0 s; after
  it, 16.3 s (run C).

![RTSP scaling](benchmark_figures/rtsp_scaling.png)

## 8. CITIC-MTMC: real indoor CCTV (REAL FOOTAGE)

**Footage.** Captures 1–3, every 10th frame (2.5 fps), 5 cameras, 6,685 images per preset. The cameras are real
surveillance units: a Dahua in HallWide and Showroom (1280×720), an AXIS in HallSeg (720×576), and ieGeeks in PC
and PF (1920×1080).

**Ground truth.**

- Floor positions of the **2** participants, interpolated between the floor waypoints they stepped on, so they are
  matched within **1.0 m**.
- Other people who appear on camera are not annotated, which counts against precision.
- Each camera is scored inside its own visibility polygon from the dataset. Video frames line up with the
  ground-truth frames: the best offset is 0 frames for balanced and crowded, and 5 frames (0.2 s) for lightweight.

**Where fusion is tested.** The entrance hall, which is seen by **two overlapping real CCTV cameras**: a Dahua
(HallWide) and an AXIS (HallSeg). The scores cover the whole hall, inside either camera's visibility polygon,
across 1,337 synchronised time steps.

| Preset | HallWide (Dahua) only: P / R / F1 | HallSeg (AXIS) only: P / R / F1 | **Fused:** P / R / F1 | Count MAE (Dahua → fused) |
|---|---|---|---|---|
| lightweight | 0.92 / 0.71 / 0.80 | 0.57 / 0.47 / 0.52 | 0.72 / **0.95** / 0.82 | 0.12 → 0.16 |
| balanced | 0.82 / 0.80 / 0.81 | 0.59 / 0.49 / 0.54 | 0.71 / **0.97** / 0.82 | 0.11 → 0.16 |
| crowded | 0.91 / 0.42 / 0.58 | 0.70 / 0.30 / 0.42 | 0.77 / **0.59** / 0.67 | 0.21 → 0.19 |

**Reading.**

- **Fusing the two real CCTV cameras finds almost everyone in the hall.** Missed person-positions fall from 103–151
  (best single camera) to 14–26 for the two-stage presets.
- **The price is precision**, because the AXIS view adds false detections. Some of these may be unannotated
  passers-by.
- **On each camera's own view, single-camera F1:**

  | Camera | F1 |
  |---|---|
  | PF | 0.85–0.88 |
  | HallWide | 0.58–0.81 |
  | PC | 0.63–0.78 |
  | HallSeg | 0.61–0.71 |
  | Showroom | 0.25–0.67 |

  The balanced preset produced **1,435 false detections in the Showroom** (precision 0.15), probably from
  displayed objects or reflections. The other presets produced 98–114 there.
- **Speed per image:**

  | Preset | Mean per image (all 5 cameras) | Peak memory |
  |---|---|---|
  | lightweight | 33 ms | 403 MB |
  | crowded | 210 ms | 763 MB |
  | balanced | 242 ms | 701 MB |

  Run on an Intel Xeon 6975P-C, 4 vCPUs, CPU only.

**Live RTSP replay of the 5 real CCTV recordings at 25 fps**, unchanged app. Cameras 6–8 repeat the real streams
as a load test.

| Preset | Cameras | Analysed fps per camera | Latency per step, mean / p95 ms | Lag at end, s |
|---|---|---|---|---|
| lightweight | 1 | 1.92 | 83 / 261 | 0 |
| lightweight | 4 | 1.89 | 344 / 433 | 0 |
| balanced | 1 | 1.01 | 439 / 496 | 0 |
| balanced | 2 | 0.85 | 1,075 / 1,202 | 52 |
| crowded | 1 | 1.92 | 353 / 393 | 0 |
| crowded | 2 | 0.98 | 729 / 809 | 0 |
| crowded | 3 | 0.84 | 1,075 / 1,177 | 57 |

**Maximum single-stream analysis rate:** 4.8 fps (lightweight), 2.0 fps (crowded), 1.3 fps (balanced).

**The 6- and 8-camera runs and the disconnect run crashed with a `ValueError`.** The crash was in the synchrony
lag search when few samples arrived per minute. It is now fixed (§10, item 3). The confirming re-run on the CITIC streams ran on an AMD EPYC 9V45 runner:

- **All 22 live runs completed.** No crashes, including the 6- and 8-camera runs.
- **Camera disconnect:** recorded as 16.2 s of outage. Before the fix it was 0 s.
- **Lightweight:** kept about 1.9 analysed fps per camera with no lag on 1–4 real CCTV streams; the most it reached
  on one stream was 5.1 fps.
- **Balanced and crowded:** kept about 1 fps per camera on 2–3 streams, and fell behind live at 4 or more.

Results: `docs/benchmark_results/rtsp_citic_run2_after_sync_fix.json`.



## 9. Computing cost

| Item | lightweight | balanced | crowded |
|---|---|---|---|
| One 1920×1080 image, about 15 people: mean (p95) ms | 207 (243) | 956 (1,218) | 299 (308) |
| One 360×288 image, EPFL: mean ms | 38–56 | 200–282 | 136–180 |
| 7 synchronised 1080p views per second (sequential, one process) | 0.69 | 0.15 | 0.48 |
| Peak process memory, WILDTRACK run | 503 MB | 1,080 MB | 636 MB |
| Process CPU, of 400 % = 4 cores | about 397 % | about 397 % | about 398 % |

**Fusion step.** The app's `fuse`, run on 7 views with 140 detections, takes about 34 ms on the analysis
workspace's CPU. Only the timing comes from this measurement; the positions in it were synthetic.

**GPU.** Not available on the runners. GPU utilisation and memory are reported as none, and C-MInDS performance is
not estimated.

**Scaling with crowd size.**

- For the two-stage presets, latency grows with the number of detected people, because RTMPose runs once per
  person.
- For RTMO it stays almost flat.
- See `docs/benchmark_figures/wt_latency.png`.

![Latency](benchmark_figures/wt_latency.png)

## 10. Defects found by real footage (fixed on this branch)

1. **`OverflowError` stopped live sessions.**
   - *Cause:* the probability function used `math.exp` on a margin beyond ±709. This happened with a distant person
     whose shoulder width was near zero.
   - *Effect:* every lightweight and balanced live run crashed within seconds.
   - *Fix:* an overflow-safe logistic function, with a regression test (`tests/test_uncertainty.py`).
2. **Camera outages were recorded as 0 s.**
   - *Cause:* outages that fell in the last, unfinished minute, or that were still going on at the end, were never
     added.
   - *Fix:* `_outage_total` counts finished and ongoing outages, and the last minute is updated before it is saved,
     with a regression test (`tests/test_reliability.py`).
   - *Verified on the real streams:* a 20 s outage is now recorded as 16.3 s. Before the fix it was 0.
3. **Sessions crashed with `ValueError` when few samples arrived per minute.**
   - *Cause:* the synchrony lag search tried lags longer than the series. This happened with 6–8 real CCTV cameras
     on a slow CPU.
   - *Fix:* the lag is capped at the series length, with two regression tests, including a 6-camera,
     mixed-resolution stress test with an outage (`tests/test_reliability.py`).
4. **Still open: the live reader falls behind when inference is slow.**
   - *Cause:* frames are read in the same loop as inference, so FFmpeg's buffers grow and the app analyses
     increasingly old frames. This happened with balanced at 3 or more cameras.
   - *Recommended fix:* one reader thread per camera that keeps only the newest frame. This is not done yet, because
     it changes the reconnection logic and needs its own review.

## 11. Failure-case analysis (aggregate)

- **Distance.** Misses concentrate beyond 16 m, and are worst for RTMO at 640 px input. In a large lecture hall,
  the back rows need a camera close to them, or tiled or higher-resolution inference.
- **Occlusion.** A single camera finds only 5–38 % of people who are more than half hidden. Fusion recovers about
  half of those, but only where another camera sees them.
- **Image edges.** Only 17–54 % of people cut off by the frame edge are found.
- **Double counting.** This is the main fusion failure. It is driven by the fusion gate (§6) and by calibration
  error: above about 10 px of calibration noise, F1 drops sharply (§5.5).
- **Unsynchronised cameras.** A 1 s offset already costs 0.04 F1 with people walking. Seated students move less,
  but cameras should still be aligned (`estimate_camera_offsets.py`).
- **Domain gap.** None of the footage is a lecture hall. WILDTRACK is an outdoor plaza; EPFL is a small lab with
  low-resolution cameras; CITIC is building corridors. Seated, densely packed students and desks will behave
  differently.

## 12. Recommendations for camera placement in IIT Bombay lecture halls

These are drawn from the measurements above. They need confirming in a real hall.

1. **Use at least 2 cameras, and 3–4 for large halls.** In WILDTRACK, 2 cameras raise ground-truth coverage from
   64 % to 86 %, 3 to 95 % and 4 to 98 %.
2. **Place a second and third camera high in the back corners**, looking forward and down. One camera at the front
   loses most people beyond 16 m and behind others. A view from behind or the side sees exactly those people.
3. **Calibrate each camera with 6–8 measured floor marks**, and keep the leave-one-out error under about 5 px
   (`calibrate_camera.py`). Above 10 px, fusion degrades sharply.
4. **Set the fusion gate from the measured error, not the default.** Use the calibration error plus the foot or
   seat-point error, then check for double counting in the staged test (`docs/multicamera_test_plan.md`).
5. **Model choice on a CPU:**
   - lightweight is the only preset that handled 3–4 streams live;
   - RTMO (crowded) gave the best fused counts in a dense scene, but needs higher input resolution or tiling for
     distant people;
   - balanced needs a GPU for more than 1–2 streams.
6. **Align camera clocks** at the start of every session.

## 13. Pending (not executed; no numbers claimed)

- MEVA: overlapping indoor subset with MEVID person boxes.
- C-MInDS GPU benchmark: CUDA execution provider, maximum number of streams.
- Classroom behaviour recognition (hand raise, writing, head orientation) against compatible labels. No accessible
  dataset provides them under a usable licence.
- Staged multi-camera test in an IIT Bombay classroom with consenting volunteers (`docs/multicamera_test_plan.md`).
- Threaded latest-frame reader (§10, item 4) and its re-benchmark.
- Higher-resolution or tiled inference for distant people.
