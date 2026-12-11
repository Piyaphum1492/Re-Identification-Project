# Scripts

## Phase 2â€“3: detect, track, and re-identify people in a video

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

## Review candidate pairs and evaluate labels

Build a private, local review page from the video and Phase 3 outputs:

```powershell
.\.venv\Scripts\python.exe scripts\review_reid_candidates.py `
  --video Video\mix.mp4 `
  --detections processed\mix_reidentified_detections.csv `
  --summary processed\mix_reidentified_summary.json
Invoke-Item processed\reid_review\index.html
```

For each pair, compare the gallery crop with the returning-track crop and choose **same person**, **different people**, or **unsure**. Add a note if useful, then download `reid_annotations.json`. The page runs locally and uses crops in `processed/reid_review`; do not commit the generated crops or annotations unless they are approved for sharing.

Score the reviewed pairs against the current threshold and inspect the exploratory threshold sweep:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_reid_annotations.py `
  --annotations "$env:USERPROFILE\Downloads\reid_annotations.json" `
  --output processed\reid_review\metrics.json
```

The report excludes unsure/unlabeled pairs from binary metrics. It evaluates only surfaced candidates; it does not measure people the system failed to propose or full-video IDF1/HOTA. Keep a separate held-out set before changing thresholds, especially when the labeled set is small.

## Label full-video track identities

Candidate pairs cover only proposed matches. To measure ID fragmentation and false merges across all detected tracks, generate a second review page with three crops per local track:

```powershell
.\.venv\Scripts\python.exe scripts\annotate_video_tracks.py `
  --video Video\mix.mp4 `
  --detections processed\mix_reidentified_detections.csv `
  --summary processed\mix_reidentified_summary.json `
  --pair-annotations "$env:USERPROFILE\Downloads\reid_annotations.json"
Invoke-Item processed\reid_track_review\index.html
```

Give every visually confirmed person the same ground-truth label (for example `P01`) across all their local tracks. Confirm the suggested groups from the pair review; mark tracks `unsure` if the crops are not enough. Export `reid_track_annotations.json`, then evaluate the complete track grouping:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_track_annotations.py `
  --annotations "$env:USERPROFILE\Downloads\reid_track_annotations.json" `
  --detections processed\mix_reidentified_detections.csv `
  --output processed\reid_track_review\metrics.json
```

The report includes pairwise identity precision/recall, false-merge IDs, ground-truth identity fragmentation, and sequential ID switches. These are track-level metrics, not official frame-level IDF1/HOTA, because this tool does not annotate ground-truth bounding boxes on every frame.

## Correct ID switches inside a local track

If a local track changes from one person to another, use the interval review page to split it at the first frame of the new person. Notes containing `after frame N` or `à¸«à¸¥à¸±à¸‡ frame N` are used as suggested cut points; review and correct each suggestion using the crops. Existing confirmed whole-track labels remain as a single interval, while split intervals start pending.

```powershell
.\.venv\Scripts\python.exe scripts\annotate_track_intervals.py `
  --annotations "$env:USERPROFILE\Downloads\reid_track_annotations.json" `
  --interval-annotations "$env:USERPROFILE\Downloads\reid_interval_annotations.json"
Invoke-Item processed\reid_interval_review\index.html
```

The `--interval-annotations` argument is optional. When supplied, the page opens with that review file loaded and filters to pending/uncertain intervals by default. You can also open another JSON from the page using **Open annotation JSON**.

For every interval, set the same GT ID (such as `P01`) for the same real person and mark it labeled. Adjust interval boundaries so every track is covered without gaps or overlaps. Export `reid_interval_annotations.json`, then calculate interval-level identity metrics:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_track_intervals.py `
  --annotations "$env:USERPROFILE\Downloads\reid_interval_annotations.json" `
  --detections processed\mix_reidentified_detections.csv `
  --output processed\reid_interval_review\metrics.json
```

The interval evaluator reports labeled detection coverage, pairwise identity scores, identity fragmentation, sequential switches, and false merges. It still does not calculate official IDF1/HOTA because this project does not have ground-truth boxes for every frame. Generated pages, crops, annotation exports, and reports are local review data; do not commit them without approval.

The appearance encoder is OSNet trained on MSMT17 and loaded through the [Roboflow re-ID library](https://github.com/roboflow/re-ID); its pretrained checkpoint is published by [Kaiyang Zhou](https://huggingface.co/kaiyangzhou/osnet). Confirm each model/library license and evaluate on authorized, labeled examples before adapting this demo for deployment.

## Run and compare multiple videos

Process each authorized clip with the same baseline settings, then create a local dashboard that links to the annotated videos and per-video candidate/track review pages:

```powershell
foreach ($name in @('normal', 'suspicious', 'video')) {
  .\.venv\Scripts\python.exe scripts\process_video.py --input "Video\$name.mp4"
  .\.venv\Scripts\python.exe scripts\review_reid_candidates.py `
    --video "Video\$name.mp4" `
    --detections "processed\${name}_reidentified_detections.csv" `
    --summary "processed\${name}_reidentified_summary.json" `
    --output-dir "processed\${name}_reid_review"
  .\.venv\Scripts\python.exe scripts\annotate_video_tracks.py `
    --video "Video\$name.mp4" `
    --detections "processed\${name}_reidentified_detections.csv" `
    --summary "processed\${name}_reidentified_summary.json" `
    --output-dir "processed\${name}_track_review"
}
.\.venv\Scripts\python.exe scripts\summarize_video_runs.py
Invoke-Item processed\index.html
```

The baseline dashboard reports inference diagnostics (track counts, accepted re-ID events, and rejected candidate similarities). It is not an accuracy report: review candidate pairs and assign consistent ground-truth IDs before changing the similarity threshold. Generated videos, crops, reports, and annotations stay local under the ignored `processed/` directory.

After evaluating the downloaded `reid_annotations.json` files for the clips, aggregate their threshold sweeps without uploading the labels:

```powershell
.\.venv\Scripts\python.exe scripts\aggregate_reid_reviews.py
```

The default inputs are the mix, normal, suspicious, and video candidate-review reports. The combined report remains local at `processed/multivideo_candidate_metrics.json` and is exploratory; it is not a substitute for a held-out full-video run.

For an offline experiment that compares the current first-crop similarity against several multi-frame tracklet aggregation methods, run the scorer for each clip using its reviewed candidate file, then aggregate with leave-one-video-out checks:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_tracklet_aggregation.py `
  --video Video\normal.mp4 `
  --detections processed\normal_reidentified_detections.csv `
  --summary processed\normal_reidentified_summary.json `
  --annotations "$env:USERPROFILE\Downloads\reid_annotations (2).json" `
  --output processed\normal_reid_review\tracklet_aggregation.json
.\.venv\Scripts\python.exe scripts\aggregate_tracklet_aggregation.py
```

Repeat the scorer for the other clips using their matching annotation and output paths. The aggregated tracklet experiment uses full tracklets, including future frames, so it is an offline diagnostic. Do not treat its best threshold as an online setting until the streaming matcher is implemented and validated on held-out videos.

An opt-in streaming experiment accumulates multiple appearance samples for a new local track and retries a rejected identity match. It then rewrites the CSV and annotated video with the final consistent ID. Keep the default path as the baseline; compare this mode against reviewed labels before adopting it:

```powershell
.\.venv\Scripts\python.exe scripts\process_video.py `
  --input Video\normal.mp4 `
  --output processed\normal_tracklet_experiment.mp4 `
  --reid-tracklet-aggregation
```

