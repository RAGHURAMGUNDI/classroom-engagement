# CPU performance pass (2027-01-01)

Goal: find the slowest step of one analysed frame on a CPU, fix it, and record only measured numbers.

## How it was measured

`python profile_cpu.py` (new, `src/ceapp/perf.py`) times every step of one analysed frame with the real
models and the real code path:

| Step | What it is |
|---|---|
| `resize` | optional down-scaling of the frame (dynamic resolution) |
| `detector_prepare / _model / _decode` | YOLOX person detector: letterbox, ONNX Runtime, boxes |
| `keypoints_prepare / _model / _decode` | RTMPose: crop every person, ONNX Runtime (one batch), keypoints |
| `one_stage_model` | RTMO (the `crowded` preset) instead of detector + keypoints |
| `process` | features, tracking and per-minute counts (`SessionProcessor.process`) |

Input: a 1280x720 frame with a known number of upper bodies, made by repeating one public-domain photo
(scikit-image's NASA "astronaut") in a grid. It is a **timing input only** and says nothing about accuracy in a
classroom. Time depends on how many people are found, so it is reported for 1, 10, 30 and 45 people (the
detector finds 39 of the 45 small copies). `--video file.mp4` times real frames instead. Numbers are medians
over 5-7 passes, one camera, preset `lightweight` unless stated. Raw numbers: `docs/benchmark_results/cpu_profile_*.json`.

Machines: this project's 2-vCPU cloud workspace (Intel Xeon 2.1 GHz), and GitHub's runners through the manual
CI job `cpu-profile` (Linux 4-vCPU x86 and macOS Apple Silicon). None of them is the class laptop.

## What was slow

Before any change (workspace, 2 vCPUs), milliseconds per frame:

| People found | Total | Detector model | Keypoint crops (prepare) | Keypoint model | process |
|---|---|---|---|---|---|
| 1 | 80 | 62 | 1.2 | 15 | 0.6 |
| 10 | 162 | 46 | 9.1 | 104 | 1.7 |
| 29 | 377 | 45 | 22.4 | 303 | 4.9 |
| 39 | 670 | 63 | 35.6 | 559 | 8.9 |

The **keypoint model** is the slowest step from 10 people up (about 10 ms per person), then the detector
(~50 ms, independent of the number of people). Our own code (`process`) is under 10 ms.

## What was changed

1. **Model threads (`model.cpu_threads`, default `"all"`).** ONNX Runtime by default starts one thread per
   physical core it detects. On the workspace (2 hyper-threads on one core) it used one; on Apple Silicon it
   also left cores idle. The models now run on every CPU the program may use. `"default"` restores ONNX
   Runtime's choice, or give a number.
2. **Keypoint crops as one float32 batch.** rtmlib normalises each crop separately in float64; we now
   normalise the whole batch once in float32. The model input is identical to ~1e-6 and the real model's
   keypoints were identical to rtmlib's own per-person path (checked on the workspace).

## Results

Keypoint-crop change, workspace, 29 people: `keypoints_prepare` 22.8 → 12.7 ms (39 people: 32.0 → 17.4 ms).

Thread change, total ms per frame (medians; "default" = ONNX Runtime's own thread count):

| Machine | CPUs | People | default | all | Change |
|---|---|---|---|---|---|
| Workspace, Intel Xeon 2.1 GHz | 2 | 1 / 10 / 29 / 39 | 80 / 216 / 463 / 489 | 45 / 116 / 264 / 357 | 27-44 % faster |
| GitHub macOS runner, Apple Silicon (run 2) | 3 | 1 / 10 / 29 / 39 | 145-176 / 476-485 / 1134-1257 / 1473-1619 | 128-142 / 311-315 / 656-667 / 835-875 | 1.7-1.9x faster from 10 people |
| GitHub macOS runner, Apple Silicon (run 1) | 5 | 10 / 29 / 39 | 183 / 432 / 588 | 160 / 350 / 457 | 12-22 % faster |
| GitHub Linux runner, AMD EPYC 7763 (run 2) | 4 | 1 / 10 / 29 / 39 | 120-123 / 244-250 / 414-415 / 517-518 | 133-138 / 247-254 / 414-419 / 512-522 | no difference |
| GitHub Linux runner, Intel Xeon 8573C (run 1) | 4 | 1 / 10 / 29 / 39 | 44 / 111 / 243 / 315 | 106 / 182 / 288 / 348 | **slower** (not alternated, see below) |
| `crowded` preset, macOS runner (run 2) | 3 | 10 / 14 | 1110-1166 / 1000-1153 | 602 / 576-608 | ~1.8x faster |
| `crowded` preset, Linux EPYC (run 2) | 4 | 10 / 14 | 364-365 / 370-371 | 358-360 / 365-368 | no difference |

Ranges are two runs of each setting. In run 2 the job alternated default, all, default, all on the same
machine, so a slow-down of the shared runner would show in both settings. Run 1 measured default first, then
all; on the Intel 4-vCPU runner "all" came out slower, which run 2 could not repeat because it got an AMD
machine. It may be noise on a shared runner, or hyper-threading may really hurt there. So:
**on the class laptop, run `python profile_cpu.py --threads default,all` once and keep the faster setting.**

## What this means for a class

With 2 cameras at `process_fps: 2` the app wants 4 analysed frames per second, i.e. at most about 250 ms per
frame per camera. On these machines a 29-person frame took 264 ms (workspace), 414 ms (Linux runner) and
656 ms (3-core macOS runner) after the changes, so on machines like these fewer than 2 frames per second per
camera would be analysed with 30 students. By design the app does not queue old frames when it is slower:
the newest-frame reader hands over the latest picture, and the sampler spaces frames out when a frame takes
longer than its budget (`sampling.latency_budget_ms`). That was verified live only with 2 people
(docs/LIVE_E2E_TEST.md: 1.74 frames/s per camera, worst delay 1.2 s), not yet with 30. Per-minute counts
need only a few frames per minute. The class laptop has not been measured yet.

## Not done

- Not measured on the class laptop, and not with real classroom frames (run `--video` on an approved recording).
- Smaller/quantised models would be faster but change accuracy; not tried, because accuracy would have to be
  re-checked first.
