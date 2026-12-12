# Round 0: independent review by a separate Claude agent (not ChatGPT)

Date: 12 Dec 2026. Reviewer: a second Claude agent, started without the implementation agent's reasoning, with
instructions to be sceptical, to run code to verify claims, and to label each point VERIFIED (it ran something)
or SUSPECTED. It reviewed the work-in-progress tree (69 tests passing at the time). It edited no repository
files; its scratch scripts were outside the repository.

The findings below are the reviewer's, condensed into neutral wording. Responses and what was done are in
[CLAUDE_RESPONSE.md](CLAUDE_RESPONSE.md) (Part B), point by point.

## A. Issue 1 – disclosure channels still open

- **A1 VERIFIED.** The accessibility rule (R5) could be defeated by subtraction: `people_mean − behaviour_people`
  (class and zone) gave the exact number of students in the excluded area. Example: 6×6 simulated room with one
  exclusion region. Class 36.0 − 35.0 = 1, and the front zone 12 − 11 = 1, while `audit_database` reported no
  problem. Suggested fix: don't store `behaviour_people`, or band it, and audit the gap.
- **A2 VERIFIED.** `sync_lag_back_s` was stored when the class met k but the front and back zones did not
  (9 students, 3 per zone).
- **A3 VERIFIED (code) / SUSPECTED (impact).** Columns driven by behaviour were missing from the suppression list:
  `head_up_threshold`, `sample_fps_avg`, `scale_avg`, `tiling_pct`. Suggested a whitelist plus a test that every
  column is classified.
- **A4 SUSPECTED.** Time differencing through change points and response summaries: frames from a suppressed
  minute could still feed them. Suggested using only published minutes.
- **A5 SUSPECTED.** Differencing across consecutive minutes when one person leaves. Suggested coarser rounding
  and/or noise, and documenting the residual risk.
- **A6 VERIFIED.** The audit was narrow (no spatial R2/R4, sync lag, change points, response events, or
  behaviour/people gap). It crashed on a database without `behaviour_people`. The sanitiser only fixes what the
  audit detects. The tests lacked the "class ≥ k, zones < k" and exclusion cases.
- **A7 SUSPECTED.** Baseline profiles pooled sessions irreversibly, so deleting a session did not remove its
  contribution, and the `updated_at` purge never removed an active profile.

## B. Issue 6 – uncertainty

- **B1 VERIFIED.** The Wilson "floor" dominated the new interval: coverage 1.000 with very wide intervals.
- **B2 VERIFIED.** Track-ID fragmentation (one person split into several IDs) cut cluster-interval coverage to
  about 0.74–0.77. Suggested capping the cluster count at the most people seen at once, a small-sample
  correction, and logging fragmentation.
- **B3.** The interval covers sampling of students, not pose/classifier misclassification. The docs should say
  so; correcting for misclassification needs annotated data.
- **B4 VERIFIED.** `ci_method` was not stored.
- **B5 VERIFIED.** `session_mean_ci` (AR(1) n_eff) under-covered (0.69–0.88) and was unused.
- **B6 VERIFIED.** A response summary was stored from 3 events. The permutation null used independent random
  times across phases. Suggested at least 8 events and circular shifts within phase.

## C. Circularity and overclaiming

- `docs/validation_report.md` was stale ("24/24 passed"). F4 failed 0/30 once teacher data required consent,
  and the "no false finding" check passed on `n/a`.
- The F8 coverage check tested `wilson_interval` on iid binomial data, not the pipeline's estimator.
- F1 (phase) and F5 (actions) are circular: the simulator encodes the signatures the rules look for.
- F2 used exact homographies and identical timestamps, so it could not support issue 4. Suggested injecting
  calibration error, clock offset, jitter and frame drops.

## D. Issues 2–10 at risk of being done superficially

- **Issue 2:** stand-in contract only. A real check should pin SHA-256s, compare CoreML and CPU keypoints, check
  accuracy on a public pose subset, time 1/10/30/60 people, and pin providers.
- **Issue 3:** a once-a-minute socket poll misses short connections, macOS DNS (made by a system daemon), the
  separate Streamlit process and child processes. A "private LAN address" is not necessarily a camera. The Mac
  pf rules are untested.
- **Issue 5:** no independent annotation workflow existed yet.
- **Issue 7:** the inferred phase should be labelled as inferred everywhere.
- **Issue 8:** check that compaction covers journals and Streamlit's cache. Check the training-data terms of
  the checkpoints.
- **Issue 9:** no CI existed yet. It should include macOS arm64, a no-network job, the disclosure audit,
  dependency/licence checks, and a check that no data files are tracked.
- **Issue 10:** `docs/validation_protocol.md` was referenced but did not exist.
