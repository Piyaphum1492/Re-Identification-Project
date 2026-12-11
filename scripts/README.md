# Scripts

## Phase 2: detect and track people in a video

From the repository root in PowerShell, install the project dependencies and process the sample video:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe scripts\process_video.py --input Video\mix.mp4
```

The first run downloads the small pretrained YOLO26n model if it is not cached. The script uses the NVIDIA GPU when PyTorch reports CUDA support; otherwise it falls back to CPU. Tracking uses ByteTrack. Results are written locally to `processed/mix_tracked.mp4`, `processed/mix_detections.csv`, and `processed/mix_summary.json`. These generated files are ignored by Git.

Useful options:

```powershell
.\.venv\Scripts\python.exe scripts\process_video.py --input Video\mix.mp4 --device cpu
.\.venv\Scripts\python.exe scripts\process_video.py --input Video\mix.mp4 --output processed\review.mp4 --confidence 0.35
.\.venv\Scripts\python.exe scripts\process_video.py --input Video\mix.mp4 --max-frames 120 --output processed\preview.mp4
```

`track_id` is a temporary within-video tracking identifier. ByteTrack can bridge short occlusions, but this phase does not implement long-term person re-identification after tracks are lost, across separate videos, or across cameras. A future Re-ID phase will need appearance embeddings and conservative confidence thresholds. Process only video that you are authorized to use.
