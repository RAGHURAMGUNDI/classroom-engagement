# End-to-end live test: 2 cameras, 10 minutes (GitHub Actions, Dec 28 2026)

**Question.** Before the class test, does the unchanged app run a lecture-like stretch on two live network
cameras without falling behind live, without crashing, and recover a camera that drops out?
This checks the "Live speed" and "Reliability" rows of the pass-mark table in
[CLASS_TEST_PLAN_NEXT_SEMESTER.md](CLASS_TEST_PLAN_NEXT_SEMESTER.md) (section 4) on rented CPU machines.
It is **not** a classroom and says nothing about counting accuracy.

## Setup

| Item | Value |
|---|---|
| Footage | CITIC-MTMC capture 1, entrance hall: `HallWide` (Dahua, 1280x720) and `HallSeg` (AXIS, 720x576), 25 fps, looped. Real indoor CCTV, 2 adult participants. Licence CC BY-NC-SA 4.0 (non-commercial research), recorded by the job. |
| Live cameras | Each recording is played at its own frame rate and sent as H.264 over RTSP (FFmpeg -> MediaMTX), like an IP camera. |
| App | `pipeline.run` unchanged, newest-frame reader (`LatestFrameCapture`), preset `lightweight`, 2 analysed frames per second, CPU only. |
| Outage | Camera 2 switched off at 5:00 for 20 s, then switched back on. |
| Machine | GitHub-hosted `ubuntu-24.04`, 4 vCPU, 16.8 GB RAM, no GPU (CPU model assigned at random; listed per run). |
| How | `python benchmarks/live_e2e.py run ...`, CI job `live-e2e` (workflow_dispatch input `live_e2e=true`). |

**How delay is measured.** Each frame carries the time it was sent as a small black-and-white bar code in the
top-left corner. When the app hands a frame to the pose model, the bar code is read and
`delay = now - time sent`. The bar code is greyed out before the model sees the frame. This includes encoding,
the RTSP server, network, decoding and any wait inside the app. A real IP camera adds its own encoding delay
on top (typically a few hundred ms), which this test cannot include. Every analysed frame was measured
(0 unreadable codes in all runs).

Only aggregate numbers are kept: `docs/benchmark_results/live_e2e_run*.json`. No frame is written to disk.

## Results (final run, after the fixes below)

Run 4, AMD EPYC 7763, `live_e2e_run4_final.json`:

| Measure | Camera 1 | Camera 2 | Pass mark |
|---|---|---|---|
| Delay behind live, median | 0.17 s | 0.23 s | |
| Delay, 95th percentile | 0.21 s | 0.45 s | |
| Delay, worst frame in 10 min | 0.28 s | 1.20 s (first frames after the reconnect) | < 2 s: **met** |
| Frames analysed | 1043 | 993 | |
| Frames from camera / dropped by the newest-frame reader | 15,082 / 4,317 | 14,354 / 4,219 | (by design) |
| Reconnects / outage seconds recorded | 0 / 0 | 1 / 26.3 s | every drop recovered: **met** |
| Crash | none: exit code 0, session saved (10 minutes), no reader thread left running | | 0 crashes: **met** |

- Camera 1 delivered 15,082 frames in 604 s (25.0 per second), so no frames were lost on the way. Camera 2 had
  about 730 fewer, which matches the 20 s outage plus the reconnect wait.
- Analysis speed: 1.74 analysed frames per second per camera on average (target 2). It was lower in minutes 6-7
  (1.39 and 1.11, mean model time 360-460 ms per step) on this machine, but the worst delay stayed under 0.55 s in
  every minute except the reconnect minute, because the reader always hands over the newest frame instead of queueing old ones.
- The 20 s outage was recorded as 26.3 s: after the camera came back, the app's next retry came up to 8 s later
  (retry wait doubles 1, 2, 4, 8 s). Changed on Dec 29: retries now come at most 3 s apart (`source.reconnect_max_wait_s`); a unit test with the same 20 s outage records 20-23.5 s instead of 26.2 s. Not yet re-run live.
- The same run on an Intel Xeon 6975P-C (runs 1 and 3) analysed 1.92 frames per second with a worst delay of
  1.13-1.16 s, also at the reconnect.

## What the test found and fixed

The first three runs measured the same delays, but the app process **aborted after saving the session**
(exit code -6, `FATAL: exception not rethrown`). The data was safe, but at the end of a real lecture this would
look like a crash, and the pass mark is 0 crashes.

| Run | Machine | Exit | What we learned | Fix |
|---|---|---|---|---|
| 1 | Xeon 6975P-C | -6 | The newest-frame reader released the camera from the main thread while its own thread was still reading, leaving that thread stuck in FFmpeg at exit. | Only the reader thread releases its camera (commit "newest-frame reader: only the reader thread releases the camera"). |
| 2 | EPYC 7763 | -6 | Both reader threads were still running after the session: the app never closed its cameras; that was left to garbage collection. | `pipeline.run` closes the cameras when the session ends. |
| 3 | Xeon 6975P-C | -6 | The test's own measuring wrapper did not pass that close on, so the fix was not exercised. | Wrapper passes `close()` through. |
| 4 | EPYC 7763 | 0 | Clean exit, 0 threads left. | - |

Both app fixes have unit tests (`tests/test_latest_frame.py`).

## Limits

- Two cameras on one rented 4-core machine for 10 minutes, not a 50-minute lecture on the class laptop.
  Week 1 of the class test covers the full length.
- The publishers and the RTSP server run on the same machine as the app and compete for CPU; on a real network
  the cameras do their own encoding.
- Only 2 people are in view, so the model is lightly loaded compared with a full classroom.
- GitHub assigns different CPUs per run; numbers differ between runs (see the table above).
