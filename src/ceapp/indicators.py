"""Plain-language definitions shown in the dashboard and README.

Each entry: label, unit, how it is calculated, what it does NOT mean, and its kind:

- "measurement": computed directly from body keypoints by a fixed geometric rule
  (still subject to pose-model errors, but no assumption about the lesson);
- "derived": a statistic of measurements (change vs baseline, co-variation);
- "inferred": depends on an interpretation step (an inferred teaching phase, or an
  activity recognised from a pattern). Shown with a warning in the dashboard.

Labels describe what is observed (head raised, arm raised), never mental states
(attention, interest, engagement, understanding).
"""

MEASUREMENT, DERIVED, INFERRED = "measurement", "derived", "inferred"

INDICATORS = {
    "facing_front_pct": {
        "kind": "measurement",
        "label": "Head oriented to the front camera",
        "unit": "% of visible students",
        "how": "Nose roughly centred between the ears (or shoulders), so the head points towards the camera "
               "placed near the board. Smoothed over 10 s per person, then averaged across the class for each minute.",
        "not": "Facing the front is not the same as paying attention. A student can face the board and think about "
               "something else, or look away while thinking hard.",
    },
    "head_up_pct": {
        "kind": "measurement",
        "label": "Head raised (nose above shoulders)",
        "unit": "% of visible students",
        "how": "Nose at least 0.45 shoulder-widths above the shoulder line (config: head_up_ratio).",
        "not": "Head up does not mean listening. The threshold depends on camera height and needs calibration.",
    },
    "looking_down_pct": {
        "kind": "measurement",
        "label": "Head lowered (nose near shoulders)",
        "unit": "% of visible students",
        "how": "The opposite of head up: nose close to the shoulder line.",
        "not": "Looking down is often note-taking. The camera cannot tell writing, reading, a laptop or a phone apart, "
               "and this is not a sign of disengagement.",
    },
    "upright_pct": {
        "kind": "measurement",
        "label": "Torso near vertical",
        "unit": "% of students whose hips are visible",
        "how": "Shoulder-to-hip line within 20° of vertical. Only measured when hips are visible (see the "
               "'upright measurable' figure in Data quality); desks usually hide them.",
        "not": "Posture says little about attention on its own. From a front camera, leaning forward and leaning back "
               "are hard to tell apart in 2D.",
    },
    "hand_raises": {
        "kind": "measurement",
        "label": "Arm-raise events (wrist above nose)",
        "unit": "count per minute",
        "how": "A wrist above the nose with the elbow above the shoulder, held for at least 1 s. Counted once per raise.",
        "not": "Stretching can look like a hand raise. A low count can simply mean the lecture had no questions.",
    },
    "movement": {
        "kind": "measurement",
        "label": "Upper-body movement",
        "unit": "shoulder-widths per second",
        "how": "Average movement of upper-body points between analysed frames, scaled by body size.",
        "not": "More movement is not restlessness by default; writing, turning pages and discussion all move.",
    },
    "sync_peak": {
        "kind": "derived",
        "label": "Simultaneous head-direction changes (peak share)",
        "unit": "share of students, 0 to 1",
        "how": "Largest share of visible students whose head direction (up/down) flipped within the same 3 s window "
               "during the minute, e.g. many looking up at a new slide.",
        "not": "Synchrony shows students reacting together to something; it does not say what, or whether it helped.",
    },
}

# Research features (F1-F10). Shown in "What the numbers mean".
INDICATORS.update({
    "phase_consistent_pct": {
        "kind": "inferred",
        "label": "Posture matching the phase pattern (F1, depends on phase)",
        "unit": "% of students",
        "how": "Share of students whose posture fits the current lecture phase: lecture = head up and facing the "
               "board; individual work = head down; discussion = turned to peers; Q&A = head up. Phase comes from the "
               "instructor's schedule or is inferred from class-level signals.",
        "not": "An inferred phase is a guess. Low consistency can mean the phase was misread, not that students drifted.",
    },
    "occlusion_pct": {
        "kind": "measurement",
        "label": "Occlusion (F2)",
        "unit": "% of upper body hidden, on average",
        "how": "How much of each person's upper-body box is covered by someone nearer the camera. With several "
               "calibrated cameras, the least-hidden view of each person is used.",
        "not": "High occlusion lowers data quality; it says nothing about the hidden students.",
    },
    "sync_head_q": {
        "kind": "derived",
        "label": "Head-state co-variation Q (F3)",
        "unit": "0 to 1",
        "how": "Variance-ratio synchrony index on each student's head-up probability over the minute, "
               "for students tracked through most of it. 1 = everyone changes together.",
        "not": "Shared reactions can come from anything (a noise, a joke, a slide). Q does not say they were helpful.",
    },
    "writing_pct": {
        "kind": "inferred",
        "label": "Head-down with small wrist motion (F5)",
        "unit": "% of student-frames",
        "how": "3-second windows with head down most of the time, a wrist near the desk, and small steady wrist motion.",
        "not": "Typing, drawing and fidgeting with a pen can look the same.",
    },
    "z_head_up": {
        "kind": "derived",
        "label": "Head raised vs this session's recent level (F6)",
        "unit": "z-score",
        "how": "Exponentially weighted baseline of this class during this session; values beyond +/-3 are unusual "
               "for this class right now.",
        "not": "An unusual minute is not necessarily a bad one.",
    },
})

QUALITY = {
    "min_indicator_n": "Smallest number of people measurable for any published indicator in a valid frame of this minute (review R1-01). Never below k; a minute or zone below k is suppressed.",
    "people_mean": "Average number of people with usable upper-body points per analysed frame.",
    "coverage_pct": "People detected compared with expected_students in config (blank if not set).",
    "kpt_conf_mean": "Average model confidence for upper-body points (0 to 1).",
    "missing_kpt_pct": "Share of upper-body points too uncertain to use.",
    "upright_measurable_pct": "Share of people whose hips were visible, so posture could be measured.",
    "fps": "Frames analysed per second of processing time.",
    "latency_ms_p95": "Pose model time per frame; 95% of frames were faster than this.",
    "occlusion_pct": "Average share of each person's upper body hidden by someone nearer the camera (F2).",
    "multi_view_pct": "Share of people seen by two or more cameras (F2).",
    "unknown_pct": "Share of person-frames where a posture could not be judged because body parts were hidden (F8).",
    "uncertain": "1 = the 95% interval was too wide or too few people were visible (F8).",
    "sample_fps_avg": "Analysis rate chosen by the adaptive sampler (F9).",
    "scale_avg": "Frame scale used for pose estimation (1 = full size) (F9).",
    "tiling_pct": "Share of frames where the person detector ran on tiles to find small people (F9).",
}

INDICATORS["phase"] = {
    "kind": INFERRED,
    "label": "Teaching phase (inferred unless a schedule is given)",
    "unit": "lecture / individual work / discussion / Q&A / transition",
    "how": "From the instructor's schedule (phase_source = schedule) or, otherwise, inferred from class-level posture "
           "with transparent rules (phase_source = inferred).",
    "not": "An inferred phase is a hypothesis built from the same posture data it is later used to interpret. It is "
           "evaluated only against independent observer annotations (evaluate_phases.py).",
}
assert all(d.get("kind") in (MEASUREMENT, DERIVED, INFERRED) for d in INDICATORS.values())


# Review R1-07: what each class-level share estimates, written out once.
# Every share is a RATIO ESTIMATOR over person-frames, not an average of per-frame percentages:
#   share = sum over valid frames of (people meeting the rule) / sum over valid frames of (people measured)
# A frame is "valid" for an indicator only if at least k (min_group_size) people could be measured for
# THAT indicator; the minute is published only if valid frames are >= min_valid_frame_share of all frames
# and the smallest per-frame contributor count (min_indicator_n) is >= k.
ESTIMANDS = {
    "facing_front_pct": ("person-frames whose head points to the front camera",
                         "person-frames with nose and both ears/shoulders above the keypoint confidence threshold"),
    "head_up_pct": ("person-frames with nose >= head_up_ratio shoulder-widths above the shoulder line",
                    "person-frames with a confident nose and both shoulders"),
    "looking_down_pct": ("person-frames with nose close to the shoulder line",
                         "person-frames with a confident nose and both shoulders"),
    "upright_pct": ("person-frames with the shoulder-hip line within 20 degrees of vertical",
                    "person-frames with both hips and shoulders visible"),
    "movement": ("sum of upper-body displacement (shoulder-width units)",
                 "person-frames tracked in two consecutive sampled frames"),
    "hand_raises": ("raise onsets (wrist above nose, elbow above shoulder, held >= 1 s)",
                    "not a share: a count per minute, published only if >= k people had measurable arms"),
}
