# Deployment architecture: 1, 2 or 3 existing CCTV cameras (round 6)

IIT Bombay classrooms typically have one or two CCTV cameras, and at most three in large lecture halls. The system
is therefore designed so that:

| Cameras | Role | What the system does |
|---|---|---|
| **1** | Must work on its own | Full class-level analytics from one view. No calibration is needed for the class-level indicators; calibration is optional, for zones in metres. |
| **2** | **Primary configuration** | Adaptive fusion for occlusion recovery, complementary coverage and duplicate suppression. |
| **3** | Maximum (large halls) | The same adaptive fusion. More than 3 cameras is refused by configuration validation (`fusion.max_cameras`, default 3); it can be raised only for research runs. |

The seven-camera results in `docs/REAL_WORLD_MULTICAMERA_BENCHMARK.md` are kept as a **research reference only**.
They are not a deployment target.

No extra hardware is required. The system uses the cameras already in the room, through their RTSP streams on the
campus LAN.

## Processing chain per analysed frame

1. **Read the existing CCTV streams.** These come over the local network and must be on the approved-host
   allowlist. Nothing goes to the internet, and the OS firewall and socket monitor are unchanged.
2. **Pose estimation per camera,** locally with ONNX Runtime. Options per room:
   - **preset:** lightweight (CPU), crowded (RTMO; dense rows) or balanced (GPU);
   - **`sampling.tiles`, spatial tiling:** each camera image is also processed as 2×2 overlapping tiles, so
     distant, small students are seen at higher effective resolution. This now works for RTMO too;
   - **higher-resolution inference:** tiling is the practical way to get it with fixed-size ONNX models.
3. **Per-camera features and occlusion estimate.** Unchanged.
4. **Projection to the floor** with each camera's own calibration and its own position uncertainty
   (`cameras[i].pixel_sigma`).
5. **Adaptive fusion** (`fusion.mode: adaptive`, `ceapp.research.fusion.adaptive_fuse`):
   - **per-camera minimum score** (`cameras[i].min_person_score`): a camera with a poor view of the room needs more
     evidence before a detection counts;
   - **one view per camera per person,** with matching gated by each camera's own uncertainty;
   - **duplicate suppression:** the same person seen by two cameras is counted once;
   - **camera-specific confidence weighting** (`cameras[i].fusion_weight`): a person seen by only one camera is kept
     if that camera's weight × score ≥ `fusion.min_support`. This keeps people only one camera can see, such as
     occluded or edge-of-view students, and drops weak single-view false positives;
   - with one camera, fusion is skipped entirely.
6. **Class and zone aggregation, disclosure control (k ≥ 5), storage of aggregates only.** Unchanged.

## How the per-camera settings are chosen (no overfitting)

`benchmarks/deploy_eval.py` fits every per-camera setting on **development** footage only, and reports on
**held-out test** footage:

- minimum score;
- weight, which is the camera's development-set precision;
- position uncertainty, which is its development-set localisation error;
- `min_support`.

For a real room, the development footage would be the staged test with consenting volunteers
(`docs/multicamera_test_plan.md`). The resulting values go into `config.yaml` under that room's cameras.

## Privacy and local processing

All existing safeguards are unchanged:

- no face recognition, identity tracking or storage of video, images or audio;
- class-level aggregates only, with minimum group size 5;
- offline enforcement and the camera-host allowlist.

The added fusion steps work on per-frame floor positions that are discarded after aggregation.
