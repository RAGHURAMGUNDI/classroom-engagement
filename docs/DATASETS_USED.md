# Datasets and models used in testing

These are the data, and the parts of it, used for the real-footage tests in rounds 5 and 6:

- `docs/REAL_WORLD_MULTICAMERA_BENCHMARK.md`
- `docs/DEPLOYMENT_1_2_3_CAMERAS.md`

The footage itself is **not** stored in this repository, for privacy, licence and size reasons. Each dataset can be
downloaded from the official links below. The scripts in `benchmarks/` and the jobs in `.github/workflows/ci.yml`
download it from exactly these sources.

All tests ran on 13–14 December 2026.

---

## 1. Datasets that were tested

### 1.1 CITIC-MTMC: real indoor CCTV (main deployment test)

| | |
|---|---|
| **What it is** | Real surveillance-camera recordings inside a university research building (CITIC, University of A Coruña, Spain), for multi-camera tracking |
| **Data download (Zenodo)** | https://zenodo.org/records/17512043 (one 763 MB zip) |
| **Dataset DOI** | https://doi.org/10.5281/zenodo.17511785 |
| **Annotations, calibration, code (GitHub)** | https://github.com/GTEC-UDC/citic-mtmc-dataset |
| **Licence** | CC BY-NC-SA 4.0 (non-commercial research, with attribution). Open access on Zenodo. |
| **Cameras** | 5 real CCTV cameras: Dahua (HallWide, Showroom) at 1280×720, AXIS (HallSeg) at 720×576, ieGeek (PC, PF) at 1920×1080. All retimed to 25 fps. |
| **People** | 2 adult participants per recording |
| **Ground truth** | Floor position (metres) of each participant in every frame, interpolated between floor waypoints. Camera calibration and a visibility area for each camera. |

**What I used:**

- captures 1, 2 and 3, every 10th frame (2.5 fps);
- all 5 cameras for single-camera tests;
- **HallWide + HallSeg** for fusion, because they are the two cameras that watch the same entrance hall;
- live tests: capture 1 of all 5 cameras, replayed as RTSP camera streams at 25 fps.

**Split (round 6):** capture 1 = development (tuning); captures 2–3 = held-out test.

### 1.2 WILDTRACK: 7 calibrated cameras (all 1/2/3-camera combinations)

| | |
|---|---|
| **What it is** | Multi-camera pedestrian dataset recorded at ETH Zurich (EPFL / ETH / IDIAP) |
| **Page** | https://www.epfl.ch/labs/cvlab/data/data-wildtrack/ |
| **Download** | http://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip (6.8 GB) |
| **Paper** | Chavdarova et al., "WILDTRACK: A Multi-camera HD Dataset for Dense Unscripted Pedestrian Detection", CVPR 2018. https://openaccess.thecvf.com/content_cvpr_2018/html/Chavdarova_WILDTRACK_A_Multi-Camera_CVPR_2018_paper.html |
| **Licence** | **None stated** on the page. Used only for research benchmarking, publishing aggregate numbers only. |
| **Cameras** | 7 overlapping, calibrated HD cameras (1920×1080), outdoor plaza |
| **People** | Adults walking or standing; about 24 per frame on average (13–40) |
| **Ground truth** | 400 annotated frames: each person's floor position plus their box in every camera |

**What I used:** 200 annotated frames (every 2nd), all 7 cameras, with intrinsic and extrinsic calibration.

**Split (round 6):** first 100 frames in time = development; last 100 = held-out test.

The archive's internal zip index is broken past 4 GB, so it is extracted with `benchmarks/fix_zip_extract.py`. That
script checks every file against its stored CRC.

### 1.3 EPFL Laboratory sequence: indoor, 4 cameras

| | |
|---|---|
| **What it is** | Indoor multi-camera sequence from the EPFL "Multi-camera pedestrians" (POM) data |
| **Page** | https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/ |
| **Videos** | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c0.avi (and `6p-c1.avi`, `6p-c2.avi`, `6p-c3.avi`) |
| **Calibration** | https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/calibration-6p.txt |
| **Ground truth** | https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/gt_lab_6p.txt |
| **Paper** | Fleuret, Berclaz, Lengagne, Fua, "Multi-Camera People Tracking with a Probabilistic Occupancy Map", IEEE TPAMI 2008 |
| **Licence / terms** | Page: copyrighted by CVLab–EPFL and may be used for research purposes |
| **Cameras** | 4 synchronised cameras, 360×288, 25 fps, 2,955 frames |
| **People** | 6 adults in a lab room |
| **Ground truth** | Floor-grid cell per person, every 25th frame (119 frames) |

**What I used:**

- the 119 annotated frames from all 4 cameras, scored on head counts;
- live tests: all 4 videos replayed as RTSP camera streams at 25 fps.

Position accuracy was not scored, because the ground-truth grid format is not documented.

---

### OUC-CGE real classroom video (added Dec 2026)

- Link: https://osf.io/brd2c/ (Ocean University of China). Licence: CC BY 4.0.
- Used: 90 clips (30 per engagement level), every 10th frame. No per-student labels, so no accuracy; see
  `docs/REAL_CLASSROOM_OUC_CGE.md`.

---

## 2. Datasets checked but not used

| Dataset | Link | Why not used |
|---|---|---|
| Harvard dbCI (classroom interactions) | https://vision.seas.harvard.edu/interactions/ | Not downloadable. Analysis only on Harvard's servers, after human-subjects ethics training and IRB approval. |
| Brazilian multicamera classroom dataset | https://www.mdpi.com/1424-8220/26/20/6608 | The paper says the data is not publicly available, for student privacy. |
| SCB-Dataset (student classroom behaviour) | https://github.com/Whiffe/SCB-dataset | No open licence ("all rights reserved"), and mostly school children. |
| MEVA | https://mevadata.org/ | Open (CC BY 4.0), but 516 GB. It needs a curated indoor subset first, so it is still **pending**. |
| STBD-08 (student/teacher behaviour, 4,432 classroom images, every student labelled with a behaviour) | https://github.com/Whiffe/SCB-dataset (section 8.1) | Best fit for counting students, but only on Baidu Netdisk and with no licence statement. **Permission requested** (see `docs/classroom_data_requests.md`). |
| SAV (student action video, 758 classrooms, student boxes) | https://github.com/Ritatanz/SAV | Clips are given as web video links, not files; using them needs the authors' agreement and the video owners' terms. **Permission requested.** |
| SCB-Dataset (HuggingFace copy) | https://huggingface.co/datasets/wintonYF/SCB-Dataset | Downloadable, but the authors say academic non-commercial use only and "no use without authorization". Not used until they reply. |
| Roboflow Universe classroom sets (e.g. "students", "HeadCount_Classroom") | https://universe.roboflow.com/saraca/students-4cpox | Several are CC BY 4.0, but downloads need a (free) Roboflow account, and label quality is unknown. Usable once a team member downloads one. |
| CLASD (classroom active speaker, all students tracked) | https://arxiv.org/abs/2612.11818 | Paper from Dec 2026; no public release found yet. |

The benchmark for any of these, once allowed, is ready: `benchmarks/classroom_images.py` (YOLO-format images and labels;
reports student recall by size, and precision only when every student is labelled).

---

## 3. Models used

All models ran locally with ONNX Runtime, on CPU, with no cloud or AI API. They were downloaded through `rtmlib`.

| Model | Used in preset | Source | Licence |
|---|---|---|---|
| YOLOX-tiny + RTMPose-s | lightweight | https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose | Apache-2.0 |
| YOLOX-m + RTMPose-m | balanced | same | Apache-2.0 |
| RTMO-m | crowded | https://github.com/open-mmlab/mmpose/tree/main/projects/rtmo | Apache-2.0 |
| rtmlib (model runner) | all | https://github.com/Tau-J/rtmlib | Apache-2.0 |

The model files are also in this repository's private release `models-v1`, with SHA-256 checksums. The weights were
trained on public datasets, some of which allow only non-commercial research use; see `docs/licences.md`.

---

## 4. Where the results are

| What | File |
|---|---|
| WILDTRACK results (round 5) | `docs/benchmark_results/wildtrack_results.json` |
| EPFL Laboratory results | `docs/benchmark_results/epfl_lab_results.json` |
| CITIC results (round 5) | `docs/benchmark_results/citic_results.json` |
| 1/2/3-camera results, held-out test (round 6) | `docs/benchmark_results/deploy_wildtrack.json`, `deploy_citic.json` |
| Live RTSP camera-stream tests | `docs/benchmark_results/rtsp_*.json` |
| Dataset access checks | `docs/benchmark_results/dataset_access_log.txt` |
| Charts | `docs/benchmark_figures/` |
