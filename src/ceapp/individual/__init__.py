"""Consent-gated individual posture records (round 7). OFF by default.

Measures, per CONSENTING student, only what existing CCTV can observe: how much of the time
their head points toward the front, and long stretches with the head down. It does NOT
measure eye movement (eyes are 2-6 pixels on classroom CCTV), "focus" or attention (no
camera can), and uses NO face recognition: students are linked to records through the
seating plan (seat -> roll number), entered by the instructor from signed consent forms.

See docs/individual_module.md before enabling it.
"""
from .recorder import IndividualRecorder, IndividualConfigError, load_individual  # noqa: F401
