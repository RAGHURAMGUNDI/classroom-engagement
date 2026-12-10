# Licences of models and libraries

| Component | Licence | Notes |
|---|---|---|
| RTMPose, RTMO models (OpenMMLab) | Apache-2.0 | Weights trained on public pose datasets (COCO, AIC, CrowdPose, etc.); check those datasets' terms before any commercial use |
| YOLOX person detector (OpenMMLab release) | Apache-2.0 | Same note on training data |
| rtmlib | Apache-2.0 | Runs the models without mmcv/mmpose |
| ONNX Runtime | MIT | |
| OpenCV | Apache-2.0 | |
| NumPy, pandas | BSD-3-Clause | |
| Streamlit | Apache-2.0 | Telemetry disabled in `.streamlit/config.toml` |
| Altair | BSD-3-Clause | |
| PyYAML, psutil | MIT, BSD-3-Clause | |
| pytest | MIT | |

Not used:

- **OpenPose**: free for non-commercial use only, and its bundled Caffe is hard to build on current CUDA/cuDNN.
- **Ultralytics YOLOv8/YOLO11**: AGPL-3.0. Flag this before using it, e.g. for an SCB-Dataset baseline.

This is a summary, not legal advice. Check each project's licence file for the exact terms.
