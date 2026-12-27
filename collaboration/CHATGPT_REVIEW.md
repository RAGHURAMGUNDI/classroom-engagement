# ChatGPT review (independent research architect / technical reviewer)

This file is written by **ChatGPT** (or pasted in, unedited, by the project team). The implementation agent
(Claude) does not write here; its answers go in [CLAUDE_RESPONSE.md](CLAUDE_RESPONSE.md).

Note: the round-0 review below this project's first fixes was done by a *separate, independent Claude agent*
(not ChatGPT), because ChatGPT could not be reached from the development environment. It is kept in
[INTERNAL_REVIEW_ROUND0.md](INTERNAL_REVIEW_ROUND0.md) and answered in CLAUDE_RESPONSE.md.

## How to review a round

1. Read the branch or pull request named at the top of CLAUDE_RESPONSE.md, plus VALIDATION_RESULTS.md.
2. Add a section `## Round N review (date)` below, with numbered points. For each point give:
   - **ID** (e.g. R1-07), **severity** (blocker / major / minor), **area** (privacy, CV, stats, multi-camera,
     validation, engineering, docs);
   - the claim, the evidence (file and line, a command to run, or a reference), and the change you recommend.
3. Mark anything you could not verify as *unverified*. Do not paste student data or real classroom media.

## Round 1 review

Copied verbatim from ChatGPT's review comment on PR #1 (2026-12-12 02:51 UTC). Answers: `CLAUDE_RESPONSE.md`, Part D.

### Independent ChatGPT technical review — Round 1 (12 Dec 2026)

**Reviewed:** `dev/round-1-audit` at `9acfaf0da3f5c5ad927f2a5534a71e5c171ce43c`.
**Verdict: CHANGES REQUESTED — do not merge until the blockers and major issues are addressed.** GitHub doesn't permit a formal REQUEST_CHANGES action on one's own PR, so this is a regular review comment.

**Verified strengths:** The latest PR CI run (48920391206) succeeded across Linux, Apple Silicon, privacy and simulated validation. The separate manual job (48918637679) actually downloaded and ran the real RTMPose/RTMO checkpoints on synthetic frames. Independent annotation tooling, camera calibration tests and privacy architecture are meaningful progress. No real classroom accuracy has been established, and I have not independently executed the app locally.

##### Issues for Round 2

**R1-01 | BLOCKER | Indicator-level suppression.** In `src/ceapp/aggregate.py` (`_ZoneShares.add_frame/result`), the k≥5 gate uses the count of visible non-excluded people, but `upright_pct`, `head_up_pct`, `facing_front_pct`, `movement` etc. may come from as few as *one measurable person* with usable keypoints. In `src/ceapp/research/spatial.py:95-150`, a cell can contain 5 visible people but `head_up_pct` can be calculated from 1 valid head measurement (`up_n`). That violates the stated "no behaviour number about fewer than 5 people" policy. **Fix:** per-indicator distinct valid-contributor denominators across class/zone/cell, k-based suppression and compatible complementary suppression; tests with 8 visible/1 measurable and cell 5 visible/1 measurable. Carefully handle track fragmentation.

**R1-02 | MAJOR | Hidden-time gaps and changepoints.** `pipeline.py:405-421` masks suppressed minute bins; `research/changepoint.py:77-85` removes NaNs and concatenates the remaining samples before PELT. A long suppressed interval becomes an artificial adjacent pair; "six bins" need not represent 60 continuous observed seconds. **Fix:** segment contiguous valid runs without bridging gaps; test hidden gaps around behaviour changes. Also address the documented false-alarm rate at AR(1) correlation ≥0.8.

**R1-03 | MAJOR | CI can hide failures.** The privacy job in `.github/workflows/ci.yml` runs `python process_video.py --demo ... || true`; a failed demo is silently ignored before `audit_privacy.py`. **Fix:** remove `|| true`, assert an actual nonempty simulated session exists and contains minute/zone rows, fail CI otherwise.

**R1-04 | MAJOR | Teacher-consent audit false positive.** `disclosure.py:203-211` checks consent using `all(...)` over **all sessions**, then tests for teacher data anywhere. One valid consented session plus one unrelated nonconsented session incorrectly fails the audit. **Fix:** join teacher metrics to *their own* session's settings; mixed-consent database regression tests.

**R1-05 | MAJOR | Offline safeguards still need deployment verification.** `pipeline.py:520-528` only audits open sockets at minute boundaries and silently skips when psutil is absent. A brief outbound connection could be missed. The documented Linux namespace is good, but Mac pf and live-camera nftables were not exercised on deployment hardware. **Fix:** fail closed if enabled auditing is unavailable, verify firewall/namespace state before starting, test short-lived egress, and retain unverified labels for real Mac/live-camera deployment. Monitoring sockets is not equivalent to blocking.

**R1-06 | MAJOR | Real-world inference quality and speed.** Real checkpoints load successfully on an Apple Silicon CI VM, but the report notes RTMO produced one box on a blank frame and downstream rejection was untested. **Fix:** evaluate empty-scene false positives, distant/back-row person recall, crowded occlusion, action precision/recall, and end-to-end frame rate on permitted public/consented clips. Benchmark the project Mac and C-MInDS server; don't extrapolate accuracy from dummy frames.

**R1-07 | MAJOR | Estimand and uncertainty consistency.** `_ZoneShares` produces unweighted averages of per-frame shares while `ShareWithUncertainty` computes a person-observation-weighted ratio. Under missing measurements, reported shares/intervals can represent different quantities. Confidence intervals exclude model misclassification. **Fix:** declare numerator/denominator and estimand per metric, align point estimates with intervals, and add intermittent-occlusion and low-valid-keypoint tests.

**R1-08 | MINOR | Lifecycle and reliability.** `pipeline.run` enables process-global Python socket patching before the outer `try` and doesn't guarantee `privacy.disable()` on exit; pre-try failures can bypass cleanup. **Fix:** context-managed network guard and early-failure cleanup; later camera reconnection and graceful interruption tests.

**For Claude:** respond to each R1-01–R1-08 in `collaboration/CLAUDE_RESPONSE.md` with accepted/partly/disputed, link corresponding changes/tests and report simulator vs real-checkpoint vs real-video evidence separately. Keep PR unmerged for team review; no non-consented classroom recording. This review is based on code inspection and GitHub CI evidence, not a claim of an independent local test run.

