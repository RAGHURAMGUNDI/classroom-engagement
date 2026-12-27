# Indicator definitions

Generated from `src/ceapp/indicators.py` by `python tools_gen_indicators.py`. Do not edit by hand.

Every indicator describes **observable body pose of the class as a group**. None of them measures attention,
engagement, interest, understanding or learning. Kinds:

- **measurement**: a fixed geometric rule on body keypoints (still subject to pose-model errors);
- **derived**: a statistic of measurements (change vs baseline, co-variation);
- **inferred**: depends on an interpretation step (an inferred teaching phase, or an activity recognised
  from a pattern); a hypothesis until checked against independent human observers.

| Column | Label | Kind | Unit |
|---|---|---|---|
| `facing_front_pct` | Head oriented to the front camera | measurement | % of visible students |
| `head_up_pct` | Head raised (nose above shoulders) | measurement | % of visible students |
| `looking_down_pct` | Head lowered (nose near shoulders) | measurement | % of visible students |
| `upright_pct` | Torso near vertical | measurement | % of students whose hips are visible |
| `hand_raises` | Arm-raise events (wrist above nose) | measurement | count per minute |
| `movement` | Upper-body movement | measurement | shoulder-widths per second |
| `sync_peak` | Simultaneous head-direction changes (peak share) | derived | share of students, 0 to 1 |
| `phase_consistent_pct` | Posture matching the phase pattern (F1, depends on phase) | inferred | % of students |
| `occlusion_pct` | Occlusion (F2) | measurement | % of upper body hidden, on average |
| `sync_head_q` | Head-state co-variation Q (F3) | derived | 0 to 1 |
| `writing_pct` | Head-down with small wrist motion (F5) | inferred | % of student-frames |
| `z_head_up` | Head raised vs this session's recent level (F6) | derived | z-score |
| `phase` | Teaching phase (inferred unless a schedule is given) | inferred | lecture / individual work / discussion / Q&A / transition |

## Head oriented to the front camera (`facing_front_pct`, measurement)

**Unit:** % of visible students

**How it is calculated:** Nose roughly centred between the ears (or shoulders), so the head points towards the camera placed near the board. Smoothed over 10 s per person, then averaged across the class for each minute.

**What it does NOT mean:** Facing the front is not the same as paying attention. A student can face the board and think about something else, or look away while thinking hard.

## Head raised (nose above shoulders) (`head_up_pct`, measurement)

**Unit:** % of visible students

**How it is calculated:** Nose at least 0.45 shoulder-widths above the shoulder line (config: head_up_ratio).

**What it does NOT mean:** Head up does not mean listening. The threshold depends on camera height and needs calibration.

## Head lowered (nose near shoulders) (`looking_down_pct`, measurement)

**Unit:** % of visible students

**How it is calculated:** The opposite of head up: nose close to the shoulder line.

**What it does NOT mean:** Looking down is often note-taking. The camera cannot tell writing, reading, a laptop or a phone apart, and this is not a sign of disengagement.

## Torso near vertical (`upright_pct`, measurement)

**Unit:** % of students whose hips are visible

**How it is calculated:** Shoulder-to-hip line within 20° of vertical. Only measured when hips are visible (see the 'upright measurable' figure in Data quality); desks usually hide them.

**What it does NOT mean:** Posture says little about attention on its own. From a front camera, leaning forward and leaning back are hard to tell apart in 2D.

## Arm-raise events (wrist above nose) (`hand_raises`, measurement)

**Unit:** count per minute

**How it is calculated:** A wrist above the nose with the elbow above the shoulder, held for at least 1 s. Counted once per raise.

**What it does NOT mean:** Stretching can look like a hand raise. A low count can simply mean the lecture had no questions.

## Upper-body movement (`movement`, measurement)

**Unit:** shoulder-widths per second

**How it is calculated:** Average movement of upper-body points between analysed frames, scaled by body size.

**What it does NOT mean:** More movement is not restlessness by default; writing, turning pages and discussion all move.

## Simultaneous head-direction changes (peak share) (`sync_peak`, derived)

**Unit:** share of students, 0 to 1

**How it is calculated:** Largest share of visible students whose head direction (up/down) flipped within the same 3 s window during the minute, e.g. many looking up at a new slide.

**What it does NOT mean:** Synchrony shows students reacting together to something; it does not say what, or whether it helped.

## Posture matching the phase pattern (F1, depends on phase) (`phase_consistent_pct`, inferred)

**Unit:** % of students

**How it is calculated:** Share of students whose posture fits the current lecture phase: lecture = head up and facing the board; individual work = head down; discussion = turned to peers; Q&A = head up. Phase comes from the instructor's schedule or is inferred from class-level signals.

**What it does NOT mean:** An inferred phase is a guess. Low consistency can mean the phase was misread, not that students drifted.

## Occlusion (F2) (`occlusion_pct`, measurement)

**Unit:** % of upper body hidden, on average

**How it is calculated:** How much of each person's upper-body box is covered by someone nearer the camera. With several calibrated cameras, the least-hidden view of each person is used.

**What it does NOT mean:** High occlusion lowers data quality; it says nothing about the hidden students.

## Head-state co-variation Q (F3) (`sync_head_q`, derived)

**Unit:** 0 to 1

**How it is calculated:** Variance-ratio synchrony index on each student's head-up probability over the minute, for students tracked through most of it. 1 = everyone changes together.

**What it does NOT mean:** Shared reactions can come from anything (a noise, a joke, a slide). Q does not say they were helpful.

## Head-down with small wrist motion (F5) (`writing_pct`, inferred)

**Unit:** % of student-frames

**How it is calculated:** 3-second windows with head down most of the time, a wrist near the desk, and small steady wrist motion.

**What it does NOT mean:** Typing, drawing and fidgeting with a pen can look the same.

## Head raised vs this session's recent level (F6) (`z_head_up`, derived)

**Unit:** z-score

**How it is calculated:** Exponentially weighted baseline of this class during this session; values beyond +/-3 are unusual for this class right now.

**What it does NOT mean:** An unusual minute is not necessarily a bad one.

## Teaching phase (inferred unless a schedule is given) (`phase`, inferred)

**Unit:** lecture / individual work / discussion / Q&A / transition

**How it is calculated:** From the instructor's schedule (phase_source = schedule) or, otherwise, inferred from class-level posture with transparent rules (phase_source = inferred).

**What it does NOT mean:** An inferred phase is a hypothesis built from the same posture data it is later used to interpret. It is evaluated only against independent observer annotations (evaluate_phases.py).

## Estimands (numerator / denominator)

Class-level shares are ratio estimators over person-frames: the sum of people meeting the rule over
valid frames divided by the sum of people measured for that indicator over the same frames. A frame
counts only if at least k people were measurable for that indicator; a minute is published only if
enough frames are valid and its smallest contributor count (`min_indicator_n`) is at least k. Visible
people who could not be measured (occluded, low keypoint confidence) are left out of both parts, so
a share describes the measurable people only.

| Column | Numerator | Denominator |
|---|---|---|
| `facing_front_pct` | person-frames whose head points to the front camera | person-frames with nose and both ears/shoulders above the keypoint confidence threshold |
| `head_up_pct` | person-frames with nose >= head_up_ratio shoulder-widths above the shoulder line | person-frames with a confident nose and both shoulders |
| `looking_down_pct` | person-frames with nose close to the shoulder line | person-frames with a confident nose and both shoulders |
| `upright_pct` | person-frames with the shoulder-hip line within 20 degrees of vertical | person-frames with both hips and shoulders visible |
| `movement` | sum of upper-body displacement (shoulder-width units) | person-frames tracked in two consecutive sampled frames |
| `hand_raises` | raise onsets (wrist above nose, elbow above shoulder, held >= 1 s) | not a share: a count per minute, published only if >= k people had measurable arms |

## Data-quality columns

- `min_indicator_n`: Smallest number of people measurable for any published indicator in a valid frame of this minute (review R1-01). Never below k; a minute or zone below k is suppressed.
- `people_mean`: Average number of people with usable upper-body points per analysed frame.
- `coverage_pct`: People detected compared with expected_students in config (blank if not set).
- `kpt_conf_mean`: Average model confidence for upper-body points (0 to 1).
- `missing_kpt_pct`: Share of upper-body points too uncertain to use.
- `upright_measurable_pct`: Share of people whose hips were visible, so posture could be measured.
- `fps`: Frames analysed per second of processing time.
- `latency_ms_p95`: Pose model time per frame; 95% of frames were faster than this.
- `occlusion_pct`: Average share of each person's upper body hidden by someone nearer the camera (F2).
- `multi_view_pct`: Share of people seen by two or more cameras (F2).
- `unknown_pct`: Share of person-frames where a posture could not be judged because body parts were hidden (F8).
- `uncertain`: 1 = the 95% interval was too wide or too few people were visible (F8).
- `sample_fps_avg`: Analysis rate chosen by the adaptive sampler (F9).
- `scale_avg`: Frame scale used for pose estimation (1 = full size) (F9).
- `tiling_pct`: Share of frames where the person detector ran on tiles to find small people (F9).

Thresholds are in `config.yaml` under `features`. They are starting guesses and must be calibrated
against approved footage and human observer ratings.
