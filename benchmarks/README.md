# Real-footage benchmarks

The benchmarks run the **real** pretrained models (YOLOX, RTMPose and RTMO via ONNX Runtime) on **real** research
footage. They use the app's own pose backend and fusion code. Results:
`docs/REAL_WORLD_MULTICAMERA_BENCHMARK.md`.

| Script | Footage | What it measures |
|---|---|---|
| `wildtrack.py infer / evaluate` | WILDTRACK: 7 calibrated cameras, 1080p | Per-view detection P/R/F1, distance and occlusion breakdown, fusion vs number of cameras, coverage, occlusion recovery, calibration and sync error, camera loss, latency, CPU and memory |
| `epfl_lab.py infer / evaluate` | EPFL Laboratory: indoor, 4 cameras | Head counts with one camera vs fused cameras; fusion-gate sensitivity; latency |
| `citic.py infer / evaluate` | CITIC-MTMC: real indoor CCTV, 5 cameras | Single camera vs the fused Dahua + AXIS hall pair against floor positions; latency |
| `rtsp_suite.py` (+ `rtsp_app_run.py`) | Any recordings | Live CCTV simulation: FFmpeg `-re` → MediaMTX RTSP → the unchanged app. Covers camera-count scaling, full rate, `tc netem` delay and loss, and a camera disconnect |
| `live_e2e.py run` | CITIC-MTMC hall pair (any recordings) | Lecture-like live run (default 10 min) on 2 RTSP cameras with a mid-run outage: delay behind live per analysed frame (publish-time bar code), frames dropped by the newest-frame reader, reconnects, crashes. CI input `live_e2e`. Report: `docs/LIVE_E2E_TEST.md` |
| `plots.py` | Aggregate JSON | All charts in `docs/benchmark_figures/` |
| `fix_zip_extract.py` | — | Extracts the WILDTRACK archive, whose zip offsets are broken (CRC-checked) |

**How they run.** The runs need internet access to download the datasets and models, so they run in GitHub
Actions (`ci.yml`, dispatched with the inputs below). Each job prints its aggregate results, compressed, into the
job log, because the analysis workspace cannot reach GitHub's artifact storage.

```
gh api -X POST repos/<owner>/<repo>/actions/workflows/ci.yml/dispatches -f ref=<branch> \
   -F 'inputs[wildtrack_benchmark]=true'      # or rtsp_benchmark / citic_benchmark / real_benchmark
```

**Data rules.** Footage, frames, keypoints and per-person detections stay on the CI runner and are never committed.
Only aggregate JSON (`docs/benchmark_results/`) and charts are kept.

Licences and permissions are listed in the report, §3:

| Dataset | Licence / terms |
|---|---|
| CITIC-MTMC | CC BY-NC-SA 4.0 |
| EPFL POM | Research use |
| WILDTRACK | No licence stated; research benchmarking only, aggregates only |
| OUC-CGE | CC BY 4.0 (not used: no compatible labels) |
| MEVA | CC BY 4.0 (pending) |
