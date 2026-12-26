# Requests for classroom data (Dec 2026)

Prof. Ramkumar asked us (15 Dec 2026) to find classroom data online and to test in his class next semester.
Public classroom datasets with every student labelled exist, but most have no open licence. We do not use
data without clear permission. These are the requests sent or ready to send. Update the status when a reply comes.

| Dataset | Contact | Status |
|---|---|---|
| STBD-08 / SCB-Dataset | Fan Yang (SCB-Dataset author), address in arXiv 2304.02488 | Draft below, to send |
| SAV | Zhuolin Tan, Chenqiang Gao (arXiv 2409.00926) | Draft below, to send |
| HCCB (dual CCTV, university classroom) | authors of the HCCB paper | Draft below, to send |

## Draft (same text, change the dataset name)

> Subject: Request to use <DATASET> for academic evaluation (IIT Bombay)
>
> Dear <Author>,
>
> I am a student at IIT Bombay working with Prof. Ramkumar Rajendran on privacy-preserving classroom analytics.
> We would like to use <DATASET> only to measure how well our pose-based system detects and counts students
> in classroom images.
>
> - Academic, non-commercial use only.
> - The data stays on our own machines; we will not redistribute it or publish any images from it.
> - We would publish only aggregate numbers (for example detection recall), with a citation to your paper.
> - No face recognition or identification of any person.
>
> Could you let us know whether this is allowed, and if so how best to download it (Baidu Netdisk is hard to
> reach from India; a Google Drive or HuggingFace link would help)?
>
> Thank you,
> Raghuram Gundi, IIT Bombay

## What happens when a dataset arrives

1. Keep it outside the repository (for example `~/data/<name>`). Never commit images.
2. Convert labels to YOLO format if needed (`images/`, `labels/`).
3. Run `python benchmarks/classroom_images.py --root ~/data/<name> --exhaustive --dataset-name <name>`
   (drop `--exhaustive` if not every student is labelled).
4. Commit only the JSON of aggregates to `docs/benchmark_results/` and add a row to `docs/DATASETS_USED.md`.
