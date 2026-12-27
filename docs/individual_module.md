# Individual posture records (round 7): consenting students only

**Status:** built and tested on simulated data only. Not validated on real students. Off by default.

## What it records, per consenting student, per lecture

| Column | Meaning |
|---|---|
| `minutes_seen` | Time the student's seat was occupied and the student was detected |
| `minutes_measurable` | Time their head direction could be measured reliably |
| `pct_head_toward_front` | Share of measurable time with the head up and pointing toward the front camera |
| `minutes_head_down` | Time with the head down |
| `long_head_down_episodes` | Continuous head-down stretches of at least `long_head_down_s` (default 3 min). Possibly resting or reading: **check, do not assume sleep.** |
| `longest_head_down_min` | Longest such stretch |
| `reliability` | `good` / `fair` / `low`, from how large the student is in the image (shoulder width in pixels) |
| `notes` | Why a value should be treated with caution, or is missing |

## What it does not do, and why

- **No eye tracking.** On classroom CCTV a student's eye is about 2–6 pixels wide, which is far too small to tell
  where they are looking.
- **No "focus" or "attention" score.** No camera can measure a mental state. Head direction is only an observable
  posture.
- **No face recognition.** Students are linked to records only through the seating plan. The instructor enters
  `seat_id → roll_number` from the signed consent forms, so a student who sits elsewhere is not recorded, or is
  recorded under that seat. Seats must be fixed and checked each lecture.

## Safeguards built into the code

- **Off by default.** It refuses to start without `ethics_approval_ref`, `consent_csv` and `seat_map_csv`, and
  without at least one consenting student.
- **Non-consenting seats are discarded immediately.** Nothing about them is kept.
- **No video, images or keypoints are stored.** Only the per-student table above.
- **Local files only.** Output stays on the processing machine under `individual.output_dir`, with owner-only
  permissions, and is deleted after `retention_days` (default 30).
- **Labelled output.** Every file starts with a line stating that it shows observable posture only, not focus or
  attention, together with the ethics reference.
- **Separate from class analytics.** Class-level analytics and the dashboard are unchanged and still use only
  class-level numbers with k ≥ 5.

## Known accuracy limits (read before using results for any decision)

1. **Distance.** Students far from the camera are often "low" reliability or not measurable. In the real-footage
   tests, one camera missed about 30 % of people and most of the distant ones.
2. **Writing is not inattention.** Students who look down to write notes get head-down time. Long head-down
   episodes also include reading and resting while listening.
3. **Seat-based linking.** It is only as correct as the seating plan.
4. **Not yet validated.** Before any use for marks, it must be validated against human observers in a real IIT
   Bombay classroom: per-student agreement, broken down by seat distance. Students should be able to see their own
   record and dispute it.

## Set-up

1. **Consent list.** Fill `data/examples/individual_consent_TEMPLATE.csv` from the signed forms: `roll_number`,
   `seat_id`, `consented` (yes/no) and `consent_date`. Keep the real file **outside Git**.
2. **Seat map.** Fill `data/examples/individual_seat_map_TEMPLATE.csv` with one box per seat in each camera's
   image, in pixels: `seat_id`, `cam`, `x0`, `y0`, `x1`, `y1`.
3. **Config.** In `config.yaml`, set `individual.enabled: true`, `ethics_approval_ref`, `consent_csv` and
   `seat_map_csv`.
4. **Output.** After each session the table is written to `outputs/individual/session_<id>_individual.csv`.
