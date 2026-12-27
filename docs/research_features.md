# Research features (EduSense-inspired)

Ten features extend the base system. All of them keep the same rules: everything runs offline on local
hardware, no faces or identities, no video stored, only class-level (or zone/cell-level with at least
`min_group_size` people) numbers saved. Each feature has its own module in `src/ceapp/research/`, its own
tests (`tests/test_fNN_*.py`), and its own validation scenario in `validate_research_features.py`
(results: [validation_report.md](validation_report.md)).

| # | Feature | Module | Stored as | Settings |
|---|---|---|---|---|
| F1 | Context-aware behavioural recognition | `context.py` | `minutes.phase`, `phase_source`, `phase_confidence`, `phase_consistent_pct` | `context` |
| F2 | Occlusion-aware multi-camera fusion | `fusion.py` | `minutes.occlusion_pct`, `multi_view_pct`, `cameras` | `cameras`, `room` |
| F3 | Collective behaviour synchronisation | `synchrony.py` | `minutes.sync_head_q`, `sync_motion_q`, `collective_transitions`, `sync_lag_back_s` | `synchrony` |
| F4 | Teacher-student response mapping | `response.py` | `response_events`, `event_log`, `minutes.teacher_*` | `teacher`, `response` |
| F5 | Temporal skeleton action recognition | `actions.py` | `minutes.act_*`, `writing_pct` | `actions` |
| F6 | Adaptive classroom baseline | `baseline.py` | `minutes.head_up_threshold`, `z_*`; `baseline_profiles` | `baseline` |
| F7 | Spatial participation inequality | `spatial.py` | `spatial_windows`, `spatial_cells` | `spatial` |
| F8 | Accessibility- and uncertainty-aware predictions | `uncertainty.py` | `minutes.*_ci_low/high`, `uncertain`, `unknown_pct`, `excluded_pct` | `uncertainty`, `accessibility` |
| F9 | Dynamic resolution and inference sampling | `sampling.py` | `minutes.sample_fps_avg`, `scale_avg`, `tiling_pct` | `sampling`, `resolution` |
| F10 | Statistical behaviour change-point detection | `changepoint.py` | `change_points`, `minutes.cusum_*` | `changepoint` |

## F1 Context-aware behavioural recognition

**Why:** the same posture means different things in different parts of a lecture. Looking down is expected
during individual work; turning to a neighbour is expected during discussion.

**How:** each minute gets a phase: `lecture`, `individual_work`, `discussion`, `qa` or `transition`. The phase
comes from an instructor schedule (`context.schedule_csv`, columns `start_s,end_s,phase`) when given, otherwise it
is inferred with transparent rules from the minute's class-level numbers (head up, looking down, facing front,
hand raises, movement). The indicator **phase-consistent posture** is the share of students whose posture fits
the phase (lecture: head up and facing; individual work: head down; discussion: turned; Q&A: head up).

**Limits:** inferred phases are a hypothesis (80% accuracy on the simulator's non-boundary minutes). With real
data they must be compared with observer coding, or replaced by a schedule.

## F2 Occlusion-aware multi-camera fusion

**Why:** in a crowded hall, students behind others are hidden from one camera; EduSense lost accuracy here.

**How:** for every person, the share of their upper body covered by someone nearer the camera is estimated
(occlusion). With several cameras, each is calibrated once with 4 floor points (image pixels ↔ room metres),
giving a homography. People are placed on the floor plan and views from different cameras closer than
`room.fusion_radius_m` are merged, so each person is counted once. The main (first, front) camera's view is used
whenever it is not badly hidden; side cameras (`role: aux`) add people the front camera cannot see but do not
judge "facing the board".

**Limits:** needs a one-off calibration per camera. A standing person's floor position is estimated less well,
so for a few seconds they may count twice; actions are therefore counted from the main camera only.

## F3 Collective behaviour synchronisation

**How:** per minute, a variance-ratio group synchrony index Q (the kind of group-synchrony measure discussed by Richardson et al., 2012)
is computed on each student's head-up probability and movement, using students tracked through at least 80% of
the minute. Q is near 1 when the class changes together and near 1/N when students change independently. Also
recorded: collective transitions (class head-up share jumps by 20 points within 6 s) and the lag at which the
back zone's series best matches the front's.

**Limits:** shared reactions have many causes; Q says nothing about why.

## F4 Teacher-student response mapping

**How:** teacher events come from the teacher's skeleton if a camera sees them (`teacher.region`: gesture = a wrist
above the shoulder for ≥ 0.5 s; walk start = moving faster than 0.6 shoulder-widths/s for ≥ 1 s), and/or an event
log (`teacher.events_csv`, e.g. slide changes and questions). For each event type, class-level indicators are
averaged 10 s before and 2–20 s after each event. The mean change gets a bootstrap 95% interval and a permutation
p-value against the same calculation at random times, so only changes larger than random moments are flagged.

**Limits:** shows association, not cause. Needs at least 3 events of a type. The teacher is identified by
position only.

## F5 Temporal skeleton action recognition

**How:** a 3-second window of each tracked person's normalised skeleton is classified with transparent rules:
hand raise (one wrist above the head for ≥ 1 s), stretch (both arms up, which is not counted as a hand raise),
stand up (shoulders rise ≥ 0.8 shoulder-widths and stay), writing (head down, wrist near desk, small steady wrist
motion), turn to peer (head sideways ≥ 2 s). Starts are counted per minute with a 5 s cooldown. A trained
skeleton model (e.g. ST-GCN exported to ONNX) can replace the rules via `actions.model_onnx`.

**Tracking changes made for this feature:** the anonymous tracker compares positions in the image when both
frames come from the same camera, gives vertical movement less weight (standing up), and checks that apparent body
size stays similar (so a student standing up is not confused with the person behind).

**Limits:** rule-based; typing, drawing and fidgeting look like writing. Accuracy on real video is unknown until
tested with labelled clips.

## F6 Adaptive classroom baseline

**How:** (1) during the first `calibration_minutes`, a histogram of head heights is collected per zone and Otsu's
method (middle of the optimal plateau) sets the head-up threshold for that camera angle; (2) an exponentially
weighted baseline per indicator gives each minute a z-score against the class's own recent level; (3) with
`baseline.context_key` (e.g. course + room), session averages update a running mean/SD for that course.

**Limits:** calibration assumes the class shows both head-up and head-down postures early on.

## F7 Spatial participation inequality

**How:** the room is split into a grid (`spatial.rows` × `spatial.cols`, image or room coordinates). Every
`window_minutes`, each cell with at least `min_group_size` people gets head-up share, hand raises per
person-minute and movement. Across cells: Gini coefficient (0 = even) and the front-to-back gradient (points per
row).

**Limits:** cells with fewer people are dropped, so small classes may show few or no cells.

## F8 Accessibility- and uncertainty-aware predictions

**Uncertainty:** each yes/no call is a probability that moves towards 0.5 when the measurement is borderline or
the body points are unsure. Class shares get a Wilson 95% interval with the mean number of people per frame as the
sample size (conservative). Minutes are flagged `uncertain` when the interval is wider than `max_ci_width`
points or too few people are visible.

**Accessibility:** hidden or missing body parts make a feature unknown, never "no" (e.g. no visible arm ≠ hand
down). A student whose usual head height is lower is compared with their own upper-quartile head height during
the session (personal reference, never stored). `accessibility.exclude_regions` can mark areas (e.g. accessible
seating) where only presence is counted.

**Limits:** the interval treats people as independent; true uncertainty may be larger when students influence
each other.

## F9 Dynamic resolution and inference sampling

**How:** the analysis rate adapts to the latency budget (`sampling.latency_budget_ms`): slower hardware → fewer
frames; a sudden class-wide change → up to `max_fps` briefly. Frame scale adapts too: when people are large and
frames slow, the frame is shrunk; when many people are small and there is time, the person detector runs on
2×2 overlapping tiles and duplicates are merged with non-maximum suppression.

**Limits:** tiling's benefit to detection must be measured with the real detector on real footage.

## F10 Statistical behaviour change-point detection

**How:** at session end, PELT (Killick, Fearnhead & Eckley, 2012) with a Gaussian mean-shift cost runs on 10-second
bins of each indicator, with a BIC-like penalty and a robust noise estimate; changes weaker than 3 noise SDs or
smaller than 8 points, or lasting under a minute, are dropped. During the session a two-sided CUSUM gives live
alerts per minute.

**Limits:** finds when behaviour changed, not why.

## Validation

`python validate_research_features.py` runs one or more checks per feature on simulated data with a known answer
and writes [validation_report.md](validation_report.md). The simulator (`src/ceapp/simulate.py`) models a
classroom with lecture phases, slide-change responses, a teacher who walks and gestures, occlusion, one or two
cameras, a student who habitually holds their head low and one whose left arm is never visible.

## What still needs real data

Simulated validation shows each method is implemented as designed (the simulator shares the methods'
assumptions, so these are implementation checks, not accuracy results). It cannot show that:

1. the observable indicators agree with trained human observers coding the SAME observable behaviour
   (head raised, arm raised, group work) — see [validation_protocol.md](validation_protocol.md). Whether any
   indicator relates to engagement or learning is a separate research question that this system does not answer;
2. the action rules hold on real skeletons from RTMPose in IIT Bombay lecture halls (planned: a few hundred
   labelled 3-second clips of consenting volunteers);
3. inferred phases match what actually happened (independent observer annotations, scored with
   `evaluate_phases.py`; a schedule given to the app can never be its own reference);
4. results are fair across seat positions, clothing, body types and disabilities (planned: per-group error
   analysis on the labelled clips).

## References

- Ahuja, K. et al. (2019). EduSense: Practical Classroom Sensing at Scale. *Proc. ACM IMWUT* 3(3).
- Richardson, M. J. et al. (2012). Measuring group synchrony: a cluster-phase method for analyzing multivariate
  movement time-series. *Frontiers in Physiology* 3. (Verify the exact variance-ratio formulation before citing it.)
- Killick, R., Fearnhead, P., & Eckley, I. A. (2012). Optimal detection of changepoints with a linear computational
  cost. *JASA* 107(500).
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. SMC* 9(1).
- Page, E. S. (1954). Continuous inspection schemes. *Biometrika* 41.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *JASA* 22.
