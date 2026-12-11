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
        "new_identity_events": event_counts.get("new_identity", 0),
        "rejected_candidate_tracks": len(rejected),
        "rejected_candidate_max_similarity": max(rejected_scores) if rejected_scores else None,
        "rejected_candidate_mean_similarity": mean(rejected_scores) if rejected_scores else None,
        "similarity_threshold": summary.get("reidentification_threshold"),
        "processing_seconds": summary.get("processing_seconds"),
        "annotated_video": f"{stem}_reidentified.mp4",
        "candidate_review": f"{candidate_dir}/index.html",
        "track_review": f"{track_dir}/index.html",
    }


def render_page(runs: list[dict[str, Any]]) -> str:
    rows = []
    for run in runs:
        rows.append(
            "<tr>"
            f"<th>{html.escape(run['video'])}</th><td>{run['frames']:,} ({run['duration_seconds']:.1f}s)</td>"
            f"<td>{run['local_tracks']}</td><td>{run['persistent_person_ids']}</td><td>{run['detections']:,}</td>"
            f"<td>{run['reidentified_events']}</td><td>{run['rejected_candidate_tracks']}</td>"
            f"<td>{run['rejected_candidate_max_similarity']:.3f}" if run["rejected_candidate_max_similarity"] is not None else
            "<tr>" + f"<th>{html.escape(run['video'])}</th><td>{run['frames']:,} ({run['duration_seconds']:.1f}s)</td>"
            f"<td>{run['local_tracks']}</td><td>{run['persistent_person_ids']}</td><td>{run['detections']:,}</td>"
            f"<td>{run['reidentified_events']}</td><td>{run['rejected_candidate_tracks']}</td><td>â€”"
        )
        rows[-1] += (
            f"</td><td><a href='{html.escape(run['annotated_video'])}'>video</a> Â· "
            f"<a href='{html.escape(run['candidate_review'])}'>candidate review</a> Â· "
            f"<a href='{html.escape(run['track_review'])}'>track review</a></td></tr>"
        )
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Multi-video Re-ID baseline</title><style>
body{margin:0;background:#10151e;color:#edf3fa;font:15px/1.5 Segoe UI,sans-serif}main{max-width:1200px;margin:40px auto;padding:0 20px}h1{font-size:25px}.muted{color:#9eafc1}table{width:100%;border-collapse:collapse;background:#192230;border:1px solid #2a394c}th,td{text-align:left;padding:12px;border-bottom:1px solid #2a394c}a{color:#72c7ff}code{background:#0b1118;padding:2px 5px;border-radius:4px}@media(max-width:850px){main{overflow:auto}table{min-width:850px}}
</style><main><h1>Multi-video Re-ID baseline</h1><p class="muted">Same detector, tracker, OSNet model and threshold for every clip. Review links and annotated videos are local to this project.</p>
<table><thead><tr><th>Video</th><th>Frames / duration</th><th>Local tracks</th><th>Persistent IDs</th><th>Detections</th><th>Re-ID accepted</th><th>Candidate rejected</th><th>Max rejected similarity</th><th>Review / result</th></tr></thead><tbody>""" + "".join(rows) + """</tbody></table>
<p><a href="multivideo_candidate_metrics.json">Open aggregated reviewed-pair threshold report</a></p>
<p class="muted">A rejected candidate is a review prompt, not proof of a wrong identity. Do not lower the similarity threshold without reviewed labels. This dashboard does not claim IDF1/HOTA or ground-truth accuracy.</p></main></html>"""


def main() -> int:
    args = parse_args()
    processed = args.processed_dir.expanduser().resolve()
    runs = [summarize(stem, processed) for stem in args.video_stems]
    payload = {"schema_version": 1, "runs": runs,
               "scope_note": "Run-level inference diagnostics only; no ground-truth identity metrics are available for these new clips yet."}
    (processed / "multivideo_baseline.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (processed / "index.html").write_text(render_page(runs), encoding="utf-8")
    print(f"Wrote {processed / 'multivideo_baseline.json'} and {processed / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

