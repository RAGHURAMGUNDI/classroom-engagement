"""Plain-language definitions shown in the dashboard and README.

Each entry: label, unit, how it is calculated, and what it does NOT mean.
"""

INDICATORS = {
    "facing_front_pct": {
        "label": "Facing the front",
        "unit": "% of visible students",
        "how": "Nose roughly centred between the ears (or shoulders), so the head points towards the camera "
               "placed near the board. Smoothed over 10 s per person, then averaged across the class for each minute.",
        "not": "Facing the front is not the same as paying attention. A student can face the board and think about "
               "something else, or look away while thinking hard.",
    },
    "head_up_pct": {
        "label": "Head up",
        "unit": "% of visible students",
        "how": "Nose at least 0.45 shoulder-widths above the shoulder line (config: head_up_ratio).",
        "not": "Head up does not mean listening. The threshold depends on camera height and needs calibration.",
    },
    "looking_down_pct": {
        "label": "Looking down",
        "unit": "% of visible students",
        "how": "The opposite of head up: nose close to the shoulder line.",
        "not": "Looking down is often note-taking. The camera cannot tell writing, reading, a laptop or a phone apart, "
               "and this is not a sign of disengagement.",
    },
    "upright_pct": {
        "label": "Upright posture",
        "unit": "% of students whose hips are visible",
        "how": "Shoulder-to-hip line within 20° of vertical. Only measured when hips are visible (see the "
               "'upright measurable' figure in Data quality); desks usually hide them.",
        "not": "Posture says little about attention on its own. From a front camera, leaning forward and leaning back "
               "are hard to tell apart in 2D.",
    },
    "hand_raises": {
        "label": "Hand raises",
        "unit": "count per minute",
        "how": "A wrist above the nose with the elbow above the shoulder, held for at least 1 s. Counted once per raise.",
        "not": "Stretching can look like a hand raise. A low count can simply mean the lecture had no questions.",
    },
    "movement": {
        "label": "Movement",
        "unit": "shoulder-widths per second",
        "how": "Average movement of upper-body points between analysed frames, scaled by body size.",
        "not": "More movement is not restlessness by default; writing, turning pages and discussion all move.",
    },
    "sync_peak": {
        "label": "Synchrony (peak)",
        "unit": "share of students, 0 to 1",
        "how": "Largest share of visible students whose head direction (up/down) flipped within the same 3 s window "
               "during the minute, e.g. many looking up at a new slide.",
        "not": "Synchrony shows students reacting together to something; it does not say what, or whether it helped.",
    },
}

QUALITY = {
    "people_mean": "Average number of people with usable upper-body points per analysed frame.",
    "coverage_pct": "People detected compared with expected_students in config (blank if not set).",
    "kpt_conf_mean": "Average model confidence for upper-body points (0 to 1).",
    "missing_kpt_pct": "Share of upper-body points too uncertain to use.",
    "upright_measurable_pct": "Share of people whose hips were visible, so posture could be measured.",
    "fps": "Frames analysed per second of processing time.",
    "latency_ms_p95": "Pose model time per frame; 95% of frames were faster than this.",
}
