# Real classroom video test: OUC-CGE (Dec 2026)

**Data.** OUC-CGE, Ocean University of China classroom group engagement dataset, OSF project `brd2c`
(https://osf.io/brd2c/), licence **CC BY 4.0** (read from the OSF API during the run). Real classrooms, webcam
video of small student groups, clips of about 10 s at 1064x598, 30 fps. Each clip carries the authors' rating of
the group's engagement (low / medium / high).

**What was run.** 90 clips: 30 per level, evenly spaced from one archive per level (`low-3028(2001-3028)`,
`mid-2041(1-500)`, `high-2636(2191-2347)`) plus the authors' sample archives. Every 10th frame (2,148 frames).
Our three presets with the real models, on a 4-core CPU runner (Intel Xeon 6975P-C, no GPU), GitHub Actions run
52013148318. Script: `benchmarks/classroom_video.py`. Raw numbers: `docs/benchmark_results/ouc_cge_summary.json`.
No video or images were kept or committed.

**What this can and cannot show.** OUC-CGE has **no per-student boxes or counts**, so detection accuracy is
**not** measured here. What is measured: how many students are found, how steady that number is within a clip,
whether the three models agree, how many detections are clear enough for posture, and speed.

## Results

| Preset | Students found per frame | Count change frame to frame | Clear enough for posture | Time per frame (CPU) |
|---|---|---|---|---|
| lightweight | 6.5 | 0.66 | 99 % | 77 ms |
| balanced | 6.6 | 0.44 | 97 % | 334 ms |
| crowded | 6.1 | 0.32 | 72 % | 199 ms |

(means over 90 clips; "count change" = average absolute change in the number found between sampled frames,
1/3 s apart, where the true number almost never changes)

- **Agreement between models:** per-clip counts correlate r = 0.94 (lightweight vs balanced), 0.91 (lightweight vs
  crowded), 0.87 (balanced vs crowded); they differ by 0.5-0.8 students on average.
- **Students are large in these views** (shoulders about 100 px), so this is an easier setting than a lecture hall
  seen from the back, where students are often under 40 px.
- **Speed:** lightweight runs at about 13 frames/s on this CPU, far above the 2 frames/s the app needs per camera.

## Exploratory only: posture vs the authors' engagement label

| Label | head up (lightweight) | head up (balanced) | students found (lightweight) |
|---|---|---|---|
| low | 46 % | 52 % | 5.2 |
| medium | 49 % | 51 % | 6.9 |
| high | 66 % | 70 % | 7.6 |

Clips labelled "high" show more heads up; "low" and "medium" are close. This is an association between a posture
share and a human rating of observable group behaviour, on 30 clips per level that may come from the same few
sessions. It is **not** a validation, and head position is **not** attention or engagement. The count difference
also means group size differs between labels, which could drive part of the pattern.

## Limits

- No ground truth for counts here: a model that consistently misses the same student would still look "stable".
- One camera view per clip; multi-camera fusion is not tested by this dataset.
- 90 of about 7,700 clips. More clips would narrow the spread but not add accuracy information.
