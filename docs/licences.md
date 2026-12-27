# Licences of models, data and libraries

Audit date: 12 Dec 2026 (review round 1). This is an engineering summary, **not legal advice**. Before the pilot,
send this page to the IIT Bombay office that handles research licensing and agreements, together with the
project's intended use (non-commercial academic research).

## 1. Python packages (checked from installed package metadata)

`python audit_licences.py` re-checks the installed versions against the list below; CI runs it.

| Package (pinned) | Licence (from package metadata) | Notes |
|---|---|---|
| numpy 2.5.3 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | all permissive |
| opencv-python / opencv-contrib-python 5.0.0.93 | Apache-2.0 | both required by rtmlib; same cv2 module, keep versions identical |
| onnxruntime 1.29.0 | MIT | |
| rtmlib 0.0.16 | Apache-2.0 (LICENSE file in the wheel) | |
| PyYAML 6.0.3 | MIT | |
| psutil 7.2.2 | BSD-3-Clause | |
| pandas 3.0.5 | BSD-3-Clause | |
| streamlit 1.68.0 | Apache-2.0 | usage statistics off in `.streamlit/config.toml` |
| altair 6.4.0 | BSD-3-Clause | |
| tqdm (dependency of rtmlib) | MPL-2.0 AND MIT | MPL-2.0 is weak copyleft at file level: fine to use unmodified; changes to tqdm's own files would have to be shared |
| pytest 9.1.1 (tests only) | MIT | |
| onnx (tests only, stand-in models) | Apache-2.0 | |

Optional audio packages (`requirements-audio.txt`, installed only after approval; licences from package metadata):

| Package | Licence | Notes |
|---|---|---|
| webrtcvad-wheels 2.0.14.post1 | MIT (wrapper, LICENSE file in the wheel) | bundles Google's WebRTC VAD C code, which the WebRTC project distributes under a BSD-style licence (to be confirmed against the bundled source files) |
| sounddevice 0.5.2 | MIT | only for live microphones |

**Silero VAD model** (optional). The `silero_vad.onnx` file and its MIT LICENSE are extracted from the official
`silero-vad` 6.3 wheel on PyPI by `download_models.py --vad`. The licence file is checked in the wheel: "MIT
License". The wheel's PyTorch dependency is not installed. The weights are distributed under MIT; the Silero
project does not publish a dataset list in the wheel, which remains an open item to check.

No GPL/AGPL package is used. **Not used on purpose:** OpenPose (non-commercial research licence, and hard to
build) and Ultralytics YOLO (AGPL-3.0).

## 2. Model checkpoints: the code licence is not the whole story

The RTMPose, RTMO and YOLOX files come from OpenMMLab (MMPose/MMDetection projects, Apache-2.0 code). **The
weights are trained on third-party datasets whose terms are separate from the Apache-2.0 code licence.** What
could be verified in this round:

| Checkpoint (preset) | Training data (from the file name / release notes) | Data terms found | Status |
|---|---|---|---|
| `rtmpose-s/m_simcc-body7` (lightweight, balanced) | "Body7": seven public 2D body-pose datasets merged by MMPose. From memory of the MMPose README: COCO, AI Challenger, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18 | **MPII**: the download page says the dataset is "Licensed under the Simplified BSD License", but dataset cards state that commercial use is not allowed because the authors do not hold copyright in the images. **AI Challenger**: no licence text found in this round. **Others**: not checked yet | Composition **to be confirmed** against the MMPose RTMPose README (could not be opened from this workspace) |
| `rtmo-m_body7` (crowded) | Body7 (same as above) | as above | as above |
| `yolox_tiny/m_humanart` (person detector) | Human-Art (with COCO) | Human-Art is distributed "under the CC-license" after an authorisation form; a 2026 paper documents it as **CC BY-NC-SA 4.0** (non-commercial) | Non-commercial terms apply to the training data |

**Conclusion for this project.** Non-commercial academic research use at IIT Bombay is consistent with the terms
found so far. Any commercial use, or redistributing the weights, needs a separate review. The repository never
redistributes checkpoints (`models/` is gitignored); each user downloads them from OpenMMLab. `download_models.py`
prints this notice, and `verify_pose_backend.py` records each file's SHA-256 in `models/CHECKSUMS.json`.

**Open items (ROADMAP):** confirm the Body7 list from the primary MMPose source; find the AI Challenger, Halpe,
CrowdPose, sub-JHMDB and PoseTrack18 terms; record them here with links.

## 3. Data produced by the app

The SQLite database holds only class-level aggregates (see [privacy.md](privacy.md)). It is research data of the
project under the ethics approval, not open data. Do not commit it (`*.db` is gitignored).

Sources:
- MPII Human Pose download page (Max Planck Institute for Informatics), "Licensed under the Simplified BSD License".
- Voxel51 MPII Human Pose dataset card: "Commercial use is not allowed due to the fact that the authors do not have the copyright for the images themselves."
- Human-Art repository README (IDEA-Research): "Under the CC-license, Human-Art is available for download" after a request form.
- TrioPose (arXiv 2606.07053), appendix: Human-Art "is licensed under ... CC BY-NC-SA 4.0".
