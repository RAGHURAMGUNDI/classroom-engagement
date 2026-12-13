# Multi-camera fusion: staged test plan

**Question.** In a large classroom, does combining two or more cameras find people that the front camera alone
misses, especially in the back rows and behind other people, **without counting anyone twice**?

**Status.** Tested only in the simulator so far (results below). No real camera test has been done.

## Why a staged test first

A real lecture has no ground truth: nobody knows exactly who sat where at every moment. In a staged test,
volunteers sit in **seats we choose and write down beforehand**. Each result can then be checked against a
known answer.

- No lecture is disturbed.
- Only adults who have signed a consent form are in the room.
- Nothing is recorded.

## Setup (about half a day)

1. **Room.** An empty classroom with 2 or more cameras that see the seats from different angles: the room's CCTV,
   or 2–3 webcams on tripods if CCTV access takes time. One camera is the front camera (cam0) near the board.
2. **Seat plan.** Mark seat positions with a tape measure. x is metres across from the left wall; y is metres
   from the board.
3. **Calibration.** Put 6–8 tape marks on the floor. For each camera, run
   `python calibrate_camera.py --input <camera>`, click the marks and type their positions. Keep a camera only if
   its leave-one-out error is **under 0.15 m**. Above 0.3 m, fusion double counts (see the simulated results).
4. **Clock alignment.** Do one clap or light flash in view of all cameras, then run `estimate_camera_offsets.py`.
5. **Volunteers.** 15–25 adults who have signed the staged-test consent form. Nobody else is in the room.

## Scenarios (60–90 s each, about one hour in total)

| ID | Arrangement | What it tests |
|---|---|---|
| S1 | 10 people, spread out, nobody blocked | Sanity check: every source should find everyone |
| S2 | Front 3 rows full | Front rows hiding the rows behind |
| S3 | Back rows only | Distance: small, far-away people |
| S4 | Tall volunteers directly in front of marked seats (`blocked = 1`) | **Occlusion: the main question** |
| S5 | Edge columns and corners | Field-of-view edges and overlap between cameras |
| S6 | Everyone seated, then standing, turning and raising hands on cue | Movement and fast actions across cameras |
| S7 | Same as S4, but one camera's calibration deliberately done with 4 marks only | How sensitive fusion is to calibration |

| S8 | **Mock lecture, 20–30 min (almost-live use):** a real topic taught as normal; volunteers behave as they would in class, with late arrivals, early leavers, questions, pair discussion, dimmed lights and one camera unplugged for 30 s | The whole system under real-use conditions, not just seating |

### S8: mock lecture (closest to real use without a real class)

A TA or instructor teaches a short real topic. Volunteers take notes, use laptops and talk to each other, and do
not hold poses. A **cue sheet** (`data/examples/S8_mock_lecture_cues_TEMPLATE.csv`) times the events everyone agrees
to beforehand:

- a late arrival at 5 min;
- a question to the class at 7 min;
- pair discussion at 10 min;
- lights dimmed with the projector on at 15 min;
- the side camera unplugged for 30 s at 18 min;
- an early leaver at 20 min.

The seat sheet records when each seat is occupied in its `from_s` and `to_s` columns, so the expected count
changes over time.

During the run, the terminal shows live counts every 5 seconds:

```
[05:10] cam0=31  cam1=34  fused=38  expected=39  (11.8 frames/s)
```

The operator can watch whether fusion follows the late arrival, the leaver and the camera outage as they happen.
The run is scored automatically at the end.

This is still a test with consenting volunteers. It is **not** a real lecture and needs no recording.

### Before test day: check blind spots

```
python staged_multicam_test.py coverage --seats data/staged/seat_plan.csv --size 1920x1080
```

From the calibration alone, this lists:

- seats **no camera** can see (blind spots);
- seats only **one** camera sees (no backup if someone sits in front);
- how many seats each camera covers.

Move the cameras until the back rows are seen by at least two of them. Occlusion is not modelled in this check:
it finds gaps in coverage, not who will hide whom.

Before each scenario, fill in a seat sheet: `data/staged/<scenario>_seats.csv`, with columns
`seat_id,x_m,y_m,occupied,blocked`. Templates are in `data/examples/`.

## Running and scoring

```
python staged_multicam_test.py run --scenario S4_blocked --seconds 90 --confirm-consent
python staged_multicam_test.py score --seats data/staged/S4_blocked_seats.csv --points outputs/staged/S4_blocked_points.csv
```

**Processing.** Video is processed live. For every analysed frame the run logs the room position of each person
found by **each camera alone** and by the **fused result**. It logs nothing else: no images, no keypoints, no
identities. Delete the files once scoring is done.

**Scoring.** Every source is scored against the seat sheet with the same rule:

- **recall** overall, by front, middle and back band, and on blocked seats;
- **duplicates**: one person counted twice;
- **spurious detections**: a person found where nobody sits;
- **count error**;
- **location error**.

## Success criteria (proposed; to agree before the test, not after)

| Criterion | Proposed threshold |
|---|---|
| Fused recall on back **or** blocked seats vs the front camera alone | at least +0.10 |
| Fused overall recall vs the best single camera | not lower by more than 0.01 |
| Duplicates (double counting) | at most 2 per 100 occupied seats |
| Mean count error | within ±1 person |

The thresholds are fixed in `src/ceapp/research/staged_eval.py` (`CRITERIA`).

## Dry run on the simulator (SIMULATED, not real data)

`python staged_multicam_test.py simulate` runs the full procedure on the simulator with two cameras.

| Scenario (simulated) | Front camera: recall, back rows | Fused: recall, back rows | Count error, front → fused | Duplicates /100, fused |
|---|---|---|---|---|
| Sparse, 16 seats | 1.00 | 1.00 | 0.0 → 0.0 | 0.0 |
| Full room, 64 seats | 0.92 | 1.00 | −1.4 → 0.0 | 0.05 |
| Dense, 90 seats, heavy occlusion | 0.78 | 1.00 | −7.4 → −0.3 | 0.10 |
| Full room, calibration error 15 px | 0.48 | 0.72 | −1.4 → **+5.4** | **5.6** |

**Reading.**

- In the simulator, fusion recovers most of the back-row people the front camera misses.
- The **main risk is calibration**. With poor calibration, fusion starts double counting and overcounts the
  class. This is what the real test must measure, and it is why calibration error is checked before every run.
- The simulator flatters fusion: it assumes a flat floor, a fixed seated height and ideal side cameras. Real
  numbers will be worse, and only the staged test can tell us by how much.

## After the staged test

- If the criteria pass, run a live pilot in a real lecture. That needs ethics approval and the instructor's
  consent. Two human observers would count students by zone, scored with `evaluate_real_video.py`.
- Separately, measure speed on the C-MInDS GPUs: how many cameras can run in real time at the CCTV resolution.
