# data/

| Folder | What is in it | Real people? |
|---|---|---|
| `examples/` | Ready-to-copy templates and an **example** 2-camera setup (config, calibration marks, seat plan, activity log, observer sheets, staged-test seat and cue sheets) | No – example values, not measurements of a real room |
| `simulated/` | Output of the classroom **simulator**: 3 simulated lectures (all tables as CSV + the SQLite file + one offline report), multi-camera validation, staged-test dry run | No – every number is SIMULATED |
| anything else | Your own sample videos or approved recordings, for local use only | Ignored by Git: never uploaded |

**No real classroom footage, audio or results are in this repository**, by design: nothing real may be
collected before ethics approval, and even then only class-level numbers are kept (see `docs/privacy.md`).
Public benchmark videos (e.g. CrowdPose, COCO) must be licence-checked before download; put them here
locally, not in Git.
