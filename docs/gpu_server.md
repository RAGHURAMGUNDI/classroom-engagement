# Running on the C-MInDS GPU server

Do these only after the administrator has given access. Do not install drivers or CUDA yourself.

## 1. Check the server (read-only)

```bash
cat /etc/os-release; nvidia-smi; nvcc --version; python3 --version
which sinfo srun module conda apptainer docker 2>/dev/null
```

Note the GPU model, driver CUDA version (top right of `nvidia-smi`), and whether jobs go through a scheduler
such as Slurm. If GPUs only appear on compute nodes, run the steps below inside an interactive job
(for example `srun --gres=gpu:1 --pty bash`, using the partition the admin gives you).

## 2. Set up

```bash
git clone https://github.com/RAGHURAMGUNDI/classroom-engagement.git
cd classroom-engagement
python3.12 -m venv .venv && source .venv/bin/activate     # or a conda env with Python 3.11/3.12
pip install -r requirements.txt
pip uninstall -y onnxruntime
pip install onnxruntime-gpu==1.29.0                       # must match the server's CUDA; check the
                                                          # ONNX Runtime CUDA compatibility table first
python -c "import onnxruntime as o; print(o.get_available_providers())"   # look for CUDAExecutionProvider
python download_models.py --all                           # needs outbound internet once
```

If the server has no internet, run `download_models.py` on your Mac and copy the `models/` folder over with `scp`.

## 3. Run

```bash
python process_video.py --input /approved/path/video.mp4 --label "Lecture X" --preset balanced --device cuda --fps 5
```

GPU use is recorded per minute when `nvidia-smi` is available.

## 4. See the dashboard from your Mac without exposing it

The dashboard stays bound to `127.0.0.1` on the server. Use an SSH tunnel:

```bash
# on the server
./run_dashboard.sh
# on your Mac
ssh -L 8501:127.0.0.1:8501 YOUR_USER@SERVER_HOSTNAME
# then open http://127.0.0.1:8501 on your Mac
```
