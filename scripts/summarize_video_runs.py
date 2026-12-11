"""Build a local comparison dashboard for completed Re-ID video runs."""

from __future__ import annotations

import argparse
import csv
import html
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-stems", nargs="+", default=["mix", "normal", "suspicious", "video"])
    parser.add_argument("--processed-dir", type=Path, default=Path("processed"))
    return parser.parse_args()


def summarize(stem: str, processed: Path) -> dict[str, Any]:
    summary_path = processed / f"{stem}_reidentified_summary.json"
    detections_path = processed / f"{stem}_reidentified_detections.csv"
    if not summary_path.is_file() or not detections_path.is_file():
        raise FileNotFoundError(f"Missing completed outputs for '{stem}'; run process_video.py first.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with detections_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    event_counts = Counter(row["identity_event"] for row in rows)
    starts: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["identity_event"] in {"new_identity", "reidentified"}:
            starts.setdefault(row["local_track_id"], row)
    rejected = [row for row in starts.values() if row["identity_event"] == "new_identity" and row["candidate_person_id"]]
    rejected_scores = [float(row["reid_similarity"]) for row in rejected if row["reid_similarity"]]
    fps = float(summary["fps"])
    frames = int(summary["frames_processed"])
    candidate_dir = "reid_review" if stem == "mix" else f"{stem}_reid_review"
    track_dir = "reid_track_review" if stem == "mix" else f"{stem}_track_review"

    tracklet_summary_path = processed / f"{stem}_tracklet_reidentified_summary.json"
    tracklet_summary = json.loads(tracklet_summary_path.read_text(encoding="utf-8")) if tracklet_summary_path.is_file() else None
    interval_comparison = None
    if stem == "mix":
        baseline_metrics = processed / "reid_interval_review" / "metrics_latest.json"
        tracklet_metrics = processed / "reid_interval_review" / "metrics_tracklet.json"
        if baseline_metrics.is_file() and tracklet_metrics.is_file():
            interval_comparison = {
                "baseline": json.loads(baseline_metrics.read_text(encoding="utf-8")),
                "tracklet": json.loads(tracklet_metrics.read_text(encoding="utf-8")),
                "report": "reid_interval_review/metrics_tracklet.json",
            }
    return {
        "video": stem,
        "input_file": Path(summary["input"]).name,
        "frames": frames,
        "fps": fps,
        "duration_seconds": frames / fps if fps else None,
        "width": summary["width"],
        "height": summary["height"],
        "local_tracks": summary["unique_local_track_ids"],
        "persistent_person_ids": summary["persistent_person_ids"],
        "detections": summary["detection_rows"],
        "reidentified_events": event_counts.get("reidentified", 0),
        "rejected_candidate_tracks": len(rejected),
        "rejected_candidate_max_similarity": max(rejected_scores) if rejected_scores else None,
        "rejected_candidate_mean_similarity": mean(rejected_scores) if rejected_scores else None,
        "similarity_threshold": summary.get("reidentification_threshold"),
        "processing_seconds": summary.get("processing_seconds"),
        "annotated_video": f"{stem}_reidentified.mp4",
        "candidate_review": f"{candidate_dir}/index.html",
        "track_review": f"{track_dir}/index.html",
        "tracklet_persistent_person_ids": tracklet_summary.get("persistent_person_ids") if tracklet_summary else None,
        "tracklet_reidentified_events": len(tracklet_summary.get("reidentification_events", [])) if tracklet_summary else None,
        "tracklet_annotated_video": f"{stem}_tracklet_reidentified.mp4" if tracklet_summary else None,
        "tracklet_candidate_review": f"{stem}_tracklet_accepted_review/index.html" if tracklet_summary else None,
        "interval_comparison": interval_comparison,
    }


def render_page(runs: list[dict[str, Any]]) -> str:
    rows = []
    for run in runs:
        max_score = f"{run['rejected_candidate_max_similarity']:.3f}" if run["rejected_candidate_max_similarity"] is not None else "â€”"
        tracklet_ids = str(run["tracklet_persistent_person_ids"]) if run["tracklet_persistent_person_ids"] is not None else "â€”"
        tracklet_events = str(run["tracklet_reidentified_events"]) if run["tracklet_reidentified_events"] is not None else "â€”"
        links = [
            f"<a href='{html.escape(run['annotated_video'])}'>baseline video</a>",
            f"<a href='{html.escape(run['candidate_review'])}'>baseline candidates</a>",
            f"<a href='{html.escape(run['track_review'])}'>all tracks</a>",
        ]
        if run["tracklet_annotated_video"]:
            links.extend([
                f"<a href='{html.escape(run['tracklet_annotated_video'])}'>tracklet video</a>",
                f"<a href='{html.escape(run['tracklet_candidate_review'])}'>review accepted tracklet matches</a>",
            ])
        interval = "â€”"
        if run["interval_comparison"]:
            base = run["interval_comparison"]["baseline"]["pairwise_interval_identity_metrics"]["f1"]
            changed = run["interval_comparison"]["tracklet"]["pairwise_interval_identity_metrics"]["f1"]
            interval = f"{base:.3f} â†’ {changed:.3f}"
            links.append(f"<a href='{html.escape(run['interval_comparison']['report'])}'>mix metrics</a>")
        rows.append(
            f"<tr><th>{html.escape(run['video'])}</th><td>{run['frames']:,} ({run['duration_seconds']:.1f}s)</td>"
            f"<td>{run['local_tracks']}</td><td>{run['persistent_person_ids']}</td><td>{run['reidentified_events']}</td>"
            f"<td>{tracklet_ids}</td><td>{tracklet_events}</td><td>{max_score}</td><td>{interval}</td>"
            f"<td>{' Â· '.join(links)}</td></tr>"
        )
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Multi-video Re-ID runs</title><style>
body{margin:0;background:#10151e;color:#edf3fa;font:15px/1.5 Segoe UI,sans-serif}main{max-width:1400px;margin:40px auto;padding:0 20px}h1{font-size:25px}.muted{color:#9eafc1}table{width:100%;border-collapse:collapse;background:#192230;border:1px solid #2a394c}th,td{text-align:left;padding:12px;border-bottom:1px solid #2a394c}a{color:#72c7ff}@media(max-width:950px){main{overflow:auto}table{min-width:1100px}}
</style><main><h1>Multi-video Re-ID runs</h1><p class="muted">Baseline and opt-in tracklet experiments use the same detector and tracker. Tracklet IDs are experimental until candidate matches are reviewed.</p>
<table><thead><tr><th>Video</th><th>Frames / duration</th><th>Local tracks</th><th>Baseline IDs</th><th>Baseline accepted</th><th>Tracklet IDs</th><th>Tracklet accepted</th><th>Max rejected similarity</th><th>Mix interval F1 baseline â†’ tracklet</th><th>Local outputs / reviews</th></tr></thead><tbody>""" + "".join(rows) + """</tbody></table>
<p><a href="multivideo_candidate_metrics.json">Candidate threshold report</a> Â· <a href="multivideo_tracklet_experiment.json">Offline multi-frame scoring experiment</a></p>
<p class="muted">Candidate matches need human review. Full-tracklet offline scores use future frames and are not causal. Metrics are interval/candidate diagnostics, not official IDF1/HOTA.</p></main></html>"""


def main() -> int:
    args = parse_args()
    processed = args.processed_dir.expanduser().resolve()
    runs = [summarize(stem, processed) for stem in args.video_stems]
    payload = {
        "schema_version": 2,
        "runs": runs,
        "scope_note": "Run diagnostics; mix interval comparison uses reviewed labels, and new-video experiments still need candidate verification.",
    }
    (processed / "multivideo_baseline.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (processed / "index.html").write_text(render_page(runs), encoding="utf-8")
    print(f"Wrote {processed / 'multivideo_baseline.json'} and {processed / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

