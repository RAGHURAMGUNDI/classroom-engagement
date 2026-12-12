# References

**Verified 12 Dec 2026** means the bibliographic details were checked against the publisher, PubMed, the
NSF Public Access Repository, CVF open access or arXiv in this round. **Standard** means a classic reference
used for a well-known method; check its details before formal citation. Citing a work here does not mean the
project reproduces its results.

## Classroom sensing and multimodal learning analytics

1. Ahuja, K., Kim, D., Xhakaj, F., Varga, V., Xie, A., Zhang, S., Townsend, J. E., Harrison, C., Ogan, A., &
   Agarwal, Y. (2019). EduSense: Practical classroom sensing at scale. *Proc. ACM Interact. Mob. Wearable
   Ubiquitous Technol.* 3(3), Article 71. https://doi.org/10.1145/3351229 — **verified**. This is the system
   our design is inspired by. EduSense combines visual features with audio speech detection, including student
   vs instructor speech.
2. Patidar, P., Ngoon, T. J., Vogety, N., Behari, N., Harrison, C., Zimmerman, J., Ogan, A., & Agarwal, Y.
   (2024). Edulyze: Learning analytics for real-world classrooms at scale. *Journal of Learning Analytics*
   11(2), 297–313. https://doi.org/10.18608/jla.2024.8367 — **verified**. A multimodal analytics layer
   (schema-agnostic) over classroom sensing data.
3. Owens, M. T., Seidel, S. B., Wong, M., et al. (2017). Classroom sound can be used to classify teaching
   practices in college science courses. *PNAS* 114(12), 3085–3090. https://doi.org/10.1073/pnas.1618693114 —
   **verified**. DART uses the volume and variance of classroom audio to estimate time in single-voice,
   multiple-voice and no-voice activity. It is the precedent for our instructor/class speech shares.
4. Donnelly, P. J., Blanchard, N., Samei, B., Olney, A. M., Sun, X., Ward, B., Kelly, S., Nystrand, M., &
   D'Mello, S. K. (2016). Automatic teacher modeling from live classroom audio. *Proc. UMAP 2016*, 45–53 —
   **verified** (bibliographic record).
5. Donnelly, P. J., et al. (2016). Multi-sensor modeling of teacher instructional segments in live classrooms.
   *Proc. ICMI 2016* — **verified** (abstract). Fuses a teacher microphone with a room microphone. This is the
   precedent for our two-channel design and for the finding that the room channel helps for seatwork, group
   work and lecture.
6. Smith, M. K., Jones, F. H. M., Gilbert, S. L., & Wieman, C. E. (2013). The Classroom Observation Protocol
   for Undergraduate STEM (COPUS). *CBE—Life Sciences Education* 12(4), 618–627.
   https://doi.org/10.1187/cbe.13-08-0154 — **verified**. Our observer coding and the COPUS → phase mapping.

## Pose estimation

7. Jiang, T., Lu, P., Zhang, L., Ma, N., Han, R., Lyu, C., Li, Y., & Chen, K. (2023). RTMPose: Real-time
   multi-person pose estimation based on MMPose. arXiv:2303.07399 — **verified**.
8. Lu, P., Jiang, T., Li, Y., Li, X., Chen, K., & Yang, W. (2024). RTMO: Towards high-performance one-stage
   real-time multi-person pose estimation. *CVPR 2024*, 1491–1500 — **verified**. Top-down methods slow down as
   the number of people grows, which is consistent with our Apple Silicon measurements (round 1).

## Speech activity detection (software)

9. Silero Team. Silero VAD (MIT licence; ONNX model in the `silero-vad` 6.3 wheel) — licence **verified** from
   the wheel.
10. WebRTC VAD via `py-webrtcvad` / `webrtcvad-wheels` 2.0.14.post1 (MIT wrapper) — licence **verified** from
    package metadata.

## Statistics

11. DerSimonian, R., & Laird, N. (1986). Meta-analysis in clinical trials. *Controlled Clinical Trials* 7(3),
    177–188. https://doi.org/10.1016/0197-2456(86)90046-2 — **verified**.
12. Hartung, J., & Knapp, G. (2001). On tests of the overall treatment effect in meta-analysis with normally
    distributed responses. *Statistics in Medicine* — standard; the reason we use the HK interval with few
    lectures.
13. Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of
    Statistics* 17(3) — standard (block bootstrap).
14. Shrout, P. E., & Fleiss, J. L. (1979). Intraclass correlations: Uses in assessing rater reliability.
    *Psychological Bulletin* 86(2) — standard; worked example reproduced in `tests/test_evaluation.py`.
15. Krippendorff, K. (2011). Computing Krippendorff's alpha-reliability — standard; worked example reproduced
    in tests.
16. Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological
    Measurement* 20(1) — standard.
17. Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between two methods of
    clinical measurement. *Lancet* — standard.
18. Sen, P. K. (1968). Estimates of the regression coefficient based on Kendall's tau. *JASA* 63 — standard
    (Theil–Sen drift fit).
19. Chan, T. F., Golub, G. H., & LeVeque, R. J. (1983). Algorithms for computing the sample variance — standard
    (pooled per-session baselines).
