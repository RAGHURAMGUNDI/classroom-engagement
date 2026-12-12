# Annotation guidelines for human observers

For the validation protocol ([validation_protocol.md](validation_protocol.md)). Observers code **observable
behaviour only**, at class level, with no names, seat numbers or descriptions of individual students.

## General rules

- Do not open the app's dashboard, database or exports for any session you are coding. Coding is blind to the app.
- Code on the approved encrypted machine. Do not copy video, screenshots or files elsewhere.
- Count only students whose upper body (head and shoulders) is visible in the frame being coded. The instructor,
  teaching assistants and visitors are not counted.
- If you cannot decide for a student, leave them out of that category (do not guess). Record `n_visible` as all
  visible students regardless.
- Write a short note in the session log about anything unusual (camera moved, lights off, video break). Do not
  describe individual students.

## A. Snapshot counts (every 30 s: 00:00, 00:30, 01:00 …)

Pause the video at the snapshot time and count, among visible students:

| Column | Count a student when … | Do not count when … |
|---|---|---|
| `n_visible` | head and both shoulders are visible | only the top of the head is visible |
| `n_head_raised` | the nose is clearly above the line between the shoulders (head held level or raised) | head bowed so the nose is at or below shoulder level |
| `n_head_lowered` | the head is bowed: nose at or near shoulder level, face pointing at the desk/lap | head is level |
| `n_facing_front` | the face points roughly towards the front camera (both eyes visible, nose near the middle of the face) | head turned clearly sideways or back |
| `n_arm_raised` | a hand is above the head | hand at face level (e.g. resting chin on hand) |

`n_head_raised + n_head_lowered` may be less than `n_visible` (unclear cases are left out).

File: `<session>_<observer>_snapshots.csv`

```
t_s,n_visible,n_head_raised,n_head_lowered,n_facing_front,n_arm_raised
0,34,27,6,25,0
30,35,20,13,19,1
```

## B. Action events

Watch the video at normal speed (re-watching allowed) and log the **start time** of each:

| `action` | Definition |
|---|---|
| `hand_raise` | a hand goes above the head and stays at least 1 s (as if to ask/answer) |
| `stand_up` | a seated student stands fully up |
| `stretch` | both arms raised or spread briefly, not directed at the instructor |
| `turn_to_peer` | head and shoulders turn towards a neighbour for at least 3 s |

File: `<session>_<observer>_events.csv` with `t_s,action`. No identity, no seat.

## C. Teaching mode (independent of the app)

Code contiguous segments with `start_s,end_s,mode`:

| `mode` | The instructor is … / students are … |
|---|---|
| `lecture` | instructor presenting, writing on the board, or showing a demo/video; students mainly listening |
| `individual_work` | students working alone (solving, writing, worksheet, quiz) |
| `discussion` | students talking in pairs/groups |
| `qa` | instructor posing questions and students answering, or students asking |
| `transition` | administration, waiting, setting up, breaks |

Alternatively use COPUS (Smith et al., 2013) 2-minute codes in the `mode` column and run `evaluate_phases.py
--copus`; the mapping to the five modes is in that script (`COPUS_MAP`).

## Training and reliability

1. Code two practice videos that are not part of the study (public lecture recordings).
2. Compare with the second observer: ICC for snapshot counts and κ for modes (scripts in `src/ceapp/evaluation.py`).
3. Discuss disagreements and refine these definitions; record each change with a date in this file.
4. Start study coding only when ICC ≥ 0.75 and κ ≥ 0.70 on practice video.
