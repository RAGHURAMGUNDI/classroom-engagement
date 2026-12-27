# Feature 2 – Teaching Strategy Response Analytics

Module: `src/ceapp/research/strategy.py`. It extends F1 (context/phase) and F4 (teacher–student response) rather
than replacing them. There are four ways to see the results:

- dashboard tab **Teaching Strategy Analytics**;
- `report_lecture.py` (post-lecture report);
- `analyze_strategies.py` (across lectures);
- `validate_strategy.py` (statistical checks).

**The question it supports:** which teaching activities are *followed by* measurable changes in **observable**
class-level behaviour (head raised, head lowered, orientation to the front, movement, class speech)?

It is careful about two things:

- **Association, not cause.** Activities are chosen by the instructor for reasons that also affect the class
  (topic, time in the lesson, difficulty), so the analysis is observational.
- **Observable behaviour, not attention or learning.** Whether these indicators matter educationally is a
  separate question. Poll and quiz links are provided only to *explore* it.

## Consent and privacy

- The instructor's teaching is what is analysed, so the whole feature runs only with `teacher.consent: true`.
- Everything stored is class-level or zone-level.
- Per-lecture results need at least `min_events` (3) events of a type, and are flagged "few events" below 8.
- Zone curves use only frames where that zone had at least k measured students and the zone was published that
  minute (rules R1/R2).
- Suppressed minutes are masked in every series (rule R4).
- Polls and quizzes are accepted only as class-level summaries with at least k responses.

## Teaching activities

| Activity | Typical cue | Maps to phase |
|---|---|---|
| `board_teaching` | instructor writing / explaining at the board | lecture |
| `presentation` | slides, frequent slide changes | lecture |
| `questioning` | instructor poses questions, students answer | Q&A |
| `group_discussion` | students talk in pairs or groups | discussion |
| `independent_problem_solving` | students work alone | individual work |
| `transition` | admin, setting up, breaks | transition |

The **reference** is independent observer or instructor annotations (`strategy.annotations_csv`: `start_s,
end_s, activity`; guidelines in [annotation_guidelines.md](annotation_guidelines.md)). Without annotations,
activities are **inferred** from the multimodal phase plus slide-change times. That source is weak, so it is
labelled "inferred" everywhere it appears.

**Events** come from three places:
- activity onsets (`start:<activity>`);
- logged instructor events (e.g. `slide_change`);
- observer events (`strategy.events_csv`: `t_s, event`).

## Definitions

Notation: indicator series s(t) with 5 s bins; event times t_e; windows pre P = 30 s, post Q = 90 s, lag L = 5 s.

| Metric | Definition |
|---|---|
| Baseline | b_e = mean s over [t_e − P, t_e) |
| Response curve | r_e(τ) = mean s over [t_e + τ, t_e + τ + 5 s) − b_e, for τ ∈ [−P, Q) |
| Mean curve | R(τ) = mean over events of r_e(τ) |
| Event clusters | events whose analysis windows overlap (gap < P + Q) form one cluster |
| 95% band of R | percentile bootstrap over clusters |
| Effect Δ | mean over events of [ mean s over [t_e + L, t_e + L + W) − b_e ], with W = 30 s (the short-term response; pre-register it). The curve runs to Q = 90 s, so slower responses stay visible |
| 95% CI of Δ | 20 or more clusters: cluster bootstrap. Fewer: t interval on cluster means with B − 1 degrees of freedom (the bootstrap under-covers with few clusters; see below) |
| Noise band | ± z σ √((1 + ρ) / (1 − ρ)) / √B, where σ and ρ are the noise SD and lag-1 autocorrelation of s around a running median (so phase-level shifts are not "noise") and z = 2 |
| Latency | first τ ≥ 0 where \|R\| is outside the band for 2 or more consecutive bins |
| Magnitude | signed R at the largest \|R\| after the latency |
| Duration | length of that first run outside the band |
| Recovery time | time from the peak until R is back inside the band (none = not within Q) |
| Detection gate | latency, magnitude, duration and recovery are reported only if p (matched) < α = 0.05. Without the gate, a band crossing somewhere after the event occurred in about 38% of no-effect lectures |
| Context-matched baseline | pseudo-events drawn at random inside segments of the same activity as the events' context, at least 30 s from any real event. The same Δ is computed 500 times. Excess = Δ − mean(Δ_null). p = share of \|Δ_null − mean\| ≥ \|excess\|. Because the null uses the session's own series, its autocorrelation is respected |
| Between activities | difference of per-minute means between two activities (published minutes), with a 5-minute block bootstrap CI |
| Across lectures | DerSimonian–Laird random-effects pooling of the per-lecture Δ (SE from its CI): pooled effect, τ², I². The 95% CI is Hartung–Knapp (t with k − 1 df), because the DL normal interval is too narrow with few lectures; the DL interval is also kept |
| Polls / quizzes | Spearman correlation between a lecture-level indicator and the class-level % correct, with a lecture bootstrap CI. Exploratory; needs about 10 or more lectures |

## Statistical validation (synthetic, `validate_strategy.py`)

The check simulates AR(1) noise at ρ = 0.8 per 5 s bin, with a known response after each event (10 s delay,
+0.12, 20 s plateau, 15 s decay), repeated 200 times. Results are in `collaboration/VALIDATION_RESULTS.md`. In
short:

- latency and magnitude are recovered;
- the Δ CI covers the truth at about the nominal rate;
- the context-matched test keeps false positives near 5%, while a naive test treating bins as independent
  exceeds that by far;
- for events in a few overlapping clusters, the plain bootstrap under-covers, which is why the t-on-clusters
  rule is used.

## Limitations

- Instructors choose activities for reasons, so between-activity differences are confounded by topic, time of day
  and position in the lesson. Within-lecture event alignment and context-matched baselines reduce this but do not
  remove it.
- One lecture is one observation of a teaching strategy. Conclusions need many lectures, ideally with several
  instructors, pooled with random effects.
- Pose and speech detection errors are not in the intervals.
- Inferred activities come from the same signals they are compared with, so use annotations.
