# Scripts

## Phase 2–3: detect, track, and re-identify people in a video

From the repository root in PowerShell, install the project dependencies and process the sample video:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe scripts\process_video.py --input Video\mix.mp4
```

The first run downloads the YOLO26n detector and pretrained OSNet appearance model. The script uses the NVIDIA GPU when PyTorch reports CUDA support; otherwise it falls back to CPU. ByteTrack keeps short-term tracks, while OSNet embeddings compare a new track with identities that have been absent for at least two seconds. Low-confidence/small crops are skipped, and a gallery needs at least two appearance samples before it can be reused. An identity is reused only when the best cosine similarity clears `--similarity-threshold` and its margin over the runner-up clears `--ambiguity-margin`; otherwise the system assigns a new ID. Results are written locally to `processed/mix_reidentified.mp4`, `processed/mix_reidentified_detections.csv`, and `processed/mix_reidentified_summary.json`. These files and model caches are ignored by Git.

The similarity defaults are conservative starting values, not calibrated accuracy guarantees. Verify re-identification events against labeled frames from the target video before treating IDs as correct. The appearance gallery stays in memory for one video run and is not persisted across videos or restarts.

Useful options:

```powershell
.\.venv\Scripts\python.exe scripts\process_video.py --input Video\mix.mp4 --device cpu
.\.venv\Scripts\python.exe scripts\process_video.py --input Video\mix.mp4 --output processed\review.mp4 --confidence 0.35 --similarity-threshold 0.80
.\.venv\Scripts\python.exe scripts\process_video.py --input Video\mix.mp4 --reid-min-confidence 0.60 --reid-inactive-seconds 5
.\.venv\Scripts\python.exe scripts\process_video.py --input Video\mix.mp4 --max-frames 120 --output processed\preview.mp4
.\.venv\Scripts\python.exe scripts\process_video.py --input Video\mix.mp4 --disable-reid --output processed\tracking_only.mp4
```

The detection CSV separates `local_track_id` (ByteTrack) from `person_id` (appearance-matched ID) and records the identity event, best `candidate_person_id`, and similarity score. Rejected candidates remain visible for manual review. IDs are scoped to a single video run. Process only video that you are authorized to use.

The appearance encoder is OSNet trained on MSMT17 and loaded through the [Roboflow re-ID library](https://github.com/roboflow/re-ID); its pretrained checkpoint is published by [Kaiyang Zhou](https://huggingface.co/kaiyangzhou/osnet). Confirm each model/library license and evaluate on authorized, labeled examples before adapting this demo for deployment.
