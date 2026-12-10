# Indicator definitions

Generated from `src/ceapp/indicators.py` (the same text the dashboard shows).

## Facing the front
Column: `facing_front_pct` · Unit: % of visible students

**How it is calculated:** Nose roughly centred between the ears (or shoulders), so the head points towards the camera placed near the board. Smoothed over 10 s per person, then averaged across the class for each minute.

**What it does NOT mean:** Facing the front is not the same as paying attention. A student can face the board and think about something else, or look away while thinking hard.

## Head up
Column: `head_up_pct` · Unit: % of visible students

**How it is calculated:** Nose at least 0.45 shoulder-widths above the shoulder line (config: head_up_ratio).

**What it does NOT mean:** Head up does not mean listening. The threshold depends on camera height and needs calibration.

## Looking down
Column: `looking_down_pct` · Unit: % of visible students

**How it is calculated:** The opposite of head up: nose close to the shoulder line.

**What it does NOT mean:** Looking down is often note-taking. The camera cannot tell writing, reading, a laptop or a phone apart, and this is not a sign of disengagement.

## Upright posture
Column: `upright_pct` · Unit: % of students whose hips are visible

**How it is calculated:** Shoulder-to-hip line within 20° of vertical. Only measured when hips are visible (see the 'upright measurable' figure in Data quality); desks usually hide them.

**What it does NOT mean:** Posture says little about attention on its own. From a front camera, leaning forward and leaning back are hard to tell apart in 2D.

## Hand raises
Column: `hand_raises` · Unit: count per minute

**How it is calculated:** A wrist above the nose with the elbow above the shoulder, held for at least 1 s. Counted once per raise.

**What it does NOT mean:** Stretching can look like a hand raise. A low count can simply mean the lecture had no questions.

## Movement
Column: `movement` · Unit: shoulder-widths per second

**How it is calculated:** Average movement of upper-body points between analysed frames, scaled by body size.

**What it does NOT mean:** More movement is not restlessness by default; writing, turning pages and discussion all move.

## Synchrony (peak)
Column: `sync_peak` · Unit: share of students, 0 to 1

**How it is calculated:** Largest share of visible students whose head direction (up/down) flipped within the same 3 s window during the minute, e.g. many looking up at a new slide.

**What it does NOT mean:** Synchrony shows students reacting together to something; it does not say what, or whether it helped.

## Data-quality columns

- `people_mean`: Average number of people with usable upper-body points per analysed frame.
- `coverage_pct`: People detected compared with expected_students in config (blank if not set).
- `kpt_conf_mean`: Average model confidence for upper-body points (0 to 1).
- `missing_kpt_pct`: Share of upper-body points too uncertain to use.
- `upright_measurable_pct`: Share of people whose hips were visible, so posture could be measured.
- `fps`: Frames analysed per second of processing time.
- `latency_ms_p95`: Pose model time per frame; 95% of frames were faster than this.

Thresholds are in `config.yaml` under `features`. They are starting guesses and must be calibrated against approved footage and human observer ratings.
