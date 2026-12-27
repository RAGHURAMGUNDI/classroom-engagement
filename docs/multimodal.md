# Feature 1 – Multimodal classroom interaction (vision + optional audio)

Status: implemented and tested on **simulated** data and on synthetic audio waveforms. No real classroom audio
has been processed. **Audio is off by default.** It stays off until there is institutional approval: both
`audio.enabled` and `audio.approved` must be true.

## What it does and what it does not do

| Does | Does not |
|---|---|
| Speech / no-speech per 32 ms frame on each approved microphone channel (local VAD) | Transcribe speech, recognise words or language |
| Sound level relative to the room's own background | Identify voices or speakers, or tell students apart |
| Class-level shares: instructor speaking, class speaking, overlap, silence | Detect emotion, stress or "engagement" from the voice |
| Turn changes between the instructor channel and "the rest of the room" | Store audio. Samples are processed in memory and dropped |
| Fuse vision, audio and instructor-marked events into a teaching-phase estimate with an uncertainty | Run anything in the cloud, or use LLMs or AI APIs |

**Instructor channel.** It records one identifiable person, so it is used only with `teacher.consent: true`.
Without consent it is never opened, and only the room microphone is used.

**Small classes.** Audio measures are behaviour of the class. If fewer than k people are measured that minute,
they are suppressed like every other behavioural number (disclosure rule R1, `src/ceapp/disclosure.py`).

## Architecture

```mermaid
flowchart LR
  subgraph Local machine - offline
    CAM[Approved cameras] --> POSE[RTMPose / RTMO<br/>ONNX Runtime: CPU, CoreML, CUDA]
    POSE --> FEAT[Per-person features<br/>in memory only]
    FEAT --> AGG[Class / zone aggregates<br/>R1-R6 disclosure control]
    MIC[Approved microphones<br/>instructor (consent) + room] --> VAD[Local VAD<br/>energy / WebRTC / Silero]
    VAD --> ACT[Acoustic activity<br/>shares, turns, levels]
    ACT --> SYNC[A/V clock mapping<br/>offset + drift]
    SYNC --> AGG
    EV[Instructor-marked events<br/>and observer annotations] --> FUS
    AGG --> FUS[Multimodal phase fusion<br/>reliability-weighted, smoothed]
    FUS --> DB[(SQLite: class-level<br/>minutes only)]
    AGG --> STRAT[Teaching Strategy<br/>Response Analytics]
    EV --> STRAT
    STRAT --> DB
    DB --> DASH[Streamlit dashboard<br/>127.0.0.1 only]
    DB --> REP[Post-lecture report<br/>offline HTML]
  end
```

Nothing leaves the machine: [offline_deployment.md](offline_deployment.md). Raw frames and audio samples
exist only in memory, for one frame or one block.

## Definitions

### Voice activity (per frame f of 32 ms; 512 samples at 16 kHz)

- **Energy VAD** (built in):
  - band energy B_f = 10·log10 of the 300–3400 Hz power;
  - noise floor N_f = the 10th percentile of B over the last 20 s;
  - p_f = σ((B_f − N_f − 6 dB) / 2 dB), multiplied by a spectral-flatness gate, with a 200 ms hangover.
- **WebRTC VAD**: p_f = the share of the three 10 ms sub-frames voted voiced (aggressiveness 2).
- **Silero VAD**: the model's speech probability. It is run exactly as Silero's own ONNX wrapper does: a
  64-sample context plus the 512-sample chunk, with a recurrent state.
- Level L_f = 20·log10(RMS) in dBFS.

### Acoustic activity (`src/ceapp/audio/activity.py`)

| Quantity | Definition |
|---|---|
| Instructor speech I_f | 1[p_inst,f ≥ θ], with a 5-frame median filter (θ = 0.5) |
| Room speech R_f | 1[p_room,f ≥ θ], with a median filter |
| Leakage attenuation A | median over the session of (L_inst − L_room) in frames where I_f = 1 and the room VAD fires (how much quieter the instructor's voice is on the room microphone) |
| Class speech C_f | R_f · 1[¬I_f or L_room,f − (L_inst,f − A) ≥ 6 dB]: room speech that is not just the instructor leaking in |
| Overlap O_f | I_f · C_f |
| `audio_*_pct` | 100 × the share of the minute's frames in each state |
| Speech-to-silence ratio | #(I ∨ C) / #¬(I ∨ C) |
| Turn changes | Frames are labelled instructor-only, class-only or neither. Gaps under 1.5 s inside one party's speech are bridged, and runs under 1 s are dropped. The count is the number of instructor ↔ class changes per minute |
| Relative activity | L_room,f − the 10th percentile of L_room over the last 60 s (dB above the room's own background); median per minute |
| Signal quality (SNR) | max over channels of (mean L in that channel's speech frames − its 10th-percentile L) |

**Assumptions.**
- The instructor wears a close lapel microphone, so the instructor's speech is at least about 10 dB louder on it
  than on the room microphone.
- The room microphone hears the class.
- "Class speech" cannot tell one student from a group, and is not meant to.

### Audio–video synchronisation (`src/ceapp/audio/sync.py`)

t_video = a + b · t_audio. Here a is the offset in seconds, and the drift is (b − 1) · 10⁶ ppm.

- **From sync events (recommended):** a clap at the start and at the end of the session. Audio claps are sudden
  (≥ 20 dB within one frame) and loud (≥ −20 dBFS). With two or more matched events, (a, b) comes from least
  squares; with one, only the offset. Tool: `estimate_av_sync.py`.
- **Automatic:** cross-correlation of first differences of a signal both streams share, in 5-minute windows with
  2.5-minute steps. Weak windows are dropped (r < 0.15, or a second-best peak at least 0.8 × the best). A
  Theil–Sen line is then fitted through the (time, lag) points. This is reliable only with at least 3 good
  windows.

**Why drift matters.** At 100 ppm the two clocks drift apart by 0.27 s per 45 minutes. That is harmless for
per-minute shares, but it does matter for event-aligned response curves at 5 s resolution.

### Multimodal phase fusion (`src/ceapp/research/multimodal.py`)

The phases are c ∈ {lecture, individual work, discussion, Q&A, transition}.

1. **Modality models** p_V(c | x_V) and p_A(c | x_A). Both are Gaussian naive Bayes models on class-level
   features. Default parameters are written-down prior guesses; `fit()` replaces them with values estimated from
   independently annotated minutes.
2. **Event evidence** p_E: an instructor-marked event in the minute puts 0.6 probability mass on the phase it
   signals (e.g. `question` → Q&A).
3. **Reliability weights**:
   - w_V = (1 − unknown share) · min(1, measured people / 15), or 0 in a suppressed minute;
   - w_A = clip((SNR − 5) / 15, 0, 1) · (1 − clipping share), or 0 if audio is unavailable;
   - w_E = 1 if there was an event.
4. **Product-of-experts fusion:** log p_F(c) = log π(c) + w_V log p_V + w_A log p_A + w_E log p_E − log Z.
   If audio is missing, w_A = 0 and the result is identical to vision-only (automatic fallback; tested).
5. **Smoothing:** forward–backward over the lesson on a sticky Markov chain (stay probability 0.85), using
   published minutes only.
6. **Disagreement and uncertainty:**
   - D = Jensen–Shannon divergence(p_V, p_A) in bits;
   - a minute is flagged when D > 0.5 and both weights are above 0.5;
   - uncertainty is reported as the normalised entropy H(p_F) / log2 5.

## Evaluation

`evaluate_multimodal.py` compares conditions using leave-one-session-out, with random lesson plans:
- the existing vision rules;
- vision, audio, vision+audio, and vision+audio+events;
- no smoothing, and zero-shot priors;
- low SNR, 50% audio dropout, and room microphone only;
- feature ablations.

Results are in [multimodal_results.md](multimodal_results.md) (SIMULATED) and summarised in
`collaboration/VALIDATION_RESULTS.md`. On real data, the same script scores against independent observer
annotations.

## Failure cases found so far (simulated)

- **Room microphone only.** Without the instructor's lapel microphone, the instructor's voice in the room counts
  as "class speech", so lecture minutes look like Q&A or discussion. Use a lapel microphone (with consent), or
  rely on vision.
- **Discussion with heads up.** Students turned to each other often keep their heads raised. Vision then reads
  "lecture" while audio reads "discussion"; these minutes are flagged as conflicts (Multimodal timeline tab).
- **Silero on synthetic audio.** Silero is trained on real speech and does not fire on our synthetic speech-like
  signal. Synthetic tests therefore cannot validate Silero. A licensed real-speech benchmark is on the roadmap.
- **Simulator circularity.** The simulator's per-phase speech patterns are assumptions shared with the model
  priors. Simulated accuracy is therefore optimistic; only the differences between conditions are informative.
