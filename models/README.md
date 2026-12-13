# models/

The pose model files (RTMPose, RTMO, YOLOX; about 20–200 MB each) and the optional Silero VAD file
live here on your machine. They are **not stored in Git** (too large, and their training-data terms allow
non-commercial research use only), so this folder looks empty on GitHub.

Fill it with one of:

```
python download_models.py --all --vad     # from the official sources (OpenMMLab, PyPI)
python download_models.py --from-release  # from this repo's PRIVATE release "models-v1" (gh auth login first)
```

`--from-release` checks every file against `SHA256SUMS.txt`. Then run `python verify_pose_backend.py`.
Licences: `docs/licences.md`. Keep the release private; do not share the files outside the project.
