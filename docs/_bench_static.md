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
each run are given in §8. **GPU and C-MInDS performance were not measured** and are not extrapolated.
