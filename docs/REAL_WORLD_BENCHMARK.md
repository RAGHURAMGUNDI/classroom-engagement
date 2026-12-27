# Real-data benchmark: classroom datasets (round 5)

The full multi-camera results are in **`docs/REAL_WORLD_MULTICAMERA_BENCHMARK.md`**. This page answers the
earlier request to benchmark four classroom datasets, and records what could and could not be executed.

## Classroom datasets: access check (13 Dec 2026)

| Dataset | Result | Reason |
|---|---|---|
| Harvard dbCI (university lecture hall, 6 cameras) | **Not accessible** | Analysis is allowed only on Harvard's servers, after human-subjects ethics training and IRB pre-approval. |
| OUC-CGE (OSF brd2c) | Accessible (CC BY 4.0, about 31 GB); **not benchmarked** | Its only labels are group "engagement level" (high, mid, low). There are no person boxes, counts or behaviour labels, so detection, counting and behaviour accuracy cannot be scored. Predicting engagement is outside the app's design. |
| Brazilian multicamera classroom dataset (Sensors 26:6608, 2026) | **Not accessible** | "Not publicly available, due to student privacy concerns"; a public anonymised version is announced. |
| SCB-Dataset | **Not used** | No open licence ("all rights reserved"), and mostly K-12 children. Adult footage was prioritised. |

Because no accessible classroom dataset had compatible ground truth, the real-footage benchmark used three
datasets. All are adults, calibrated, with research permission:

- **CITIC-MTMC:** real indoor CCTV (CC BY-NC-SA 4.0);
- **EPFL Laboratory:** indoor, 4 cameras;
- **WILDTRACK:** 7 cameras, outdoor.

## What was executed with real models on real footage

All of the following are in the multi-camera report:

- person detection precision, recall and F1;
- head-count MAE and RMSE;
- front vs back (distance) and occlusion breakdown;
- single camera vs fusion, occlusion recovery and duplicates;
- lightweight, balanced and crowded presets;
- live RTSP replay at the original frame rate, giving FPS, latency, CPU and memory.

## Pending, with no numbers claimed

- **Classroom behaviour recognition accuracy** (hand raise, writing, head orientation). This needs a dataset with
  compatible labels and a usable licence, or the IIT Bombay staged test with consenting volunteers.
- **GPU and C-MInDS performance.** It was not measured, and is not extrapolated.

Nothing in these benchmarks measures or infers attention or engagement.
