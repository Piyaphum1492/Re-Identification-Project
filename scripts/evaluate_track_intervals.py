"""Evaluate identity assignments on reviewed intervals within local tracks."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def pair_metrics(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    tp = sum(a and p for a, p in pairs)
    fp = sum(not a and p for a, p in pairs)
    tn = sum(not a and not p for a, p in pairs)
    fn = sum(a and not p for a, p in pairs)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {"pairs": len(pairs), "true_positive": tp, "false_positive_false_merge": fp,
            "true_negative": tn, "false_negative_fragmentation": fn, "precision": precision,
            "recall": recall, "f1": 2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall else None}


def evaluate(data: dict[str, Any], rows: list[dict[str, str]]) -> dict[str, Any]:
    detections: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        detections[int(row["local_track_id"])].append(row)
    segments: list[dict[str, Any]] = []
    by_track: dict[int, dict[str, Any]] = {}
    for track in data.get("annotations", []):
        tid = int(track["local_track_id"])
        if tid in by_track:
            raise ValueError(f"Duplicate local track annotation: {tid}")
        by_track[tid] = track
        start, end = int(track["start_frame"]), int(track["end_frame"])
        parts = sorted(track.get("segments", []), key=lambda x: int(x["start_frame"]))
        cursor = start
        for index, part in enumerate(parts):
            a, b = int(part["start_frame"]), int(part["end_frame"])
            if a != cursor or b < a or b > end:
                raise ValueError(f"Track {tid} intervals have a gap, overlap, or invalid bounds near frame {cursor}")
            cursor = b + 1
            label = str(part.get("ground_truth_person_id") or "").strip()
            status = part.get("review_status", "pending")
            if status == "labeled" and not label:
                raise ValueError(f"Track {tid}, frames {a}-{b}: labeled interval has no GT identity")
            if status == "labeled":
                frames = [r for r in detections.get(tid, []) if a <= int(r["frame"]) <= b]
                if not frames:
                    raise ValueError(f"Track {tid}, frames {a}-{b}: no detections found")
                pred_ids = {int(r["person_id"]) for r in frames}
                if len(pred_ids) != 1:
                    raise ValueError(f"Track {tid}, frames {a}-{b}: multiple predicted IDs {sorted(pred_ids)}")
                segments.append({"local_track_id": tid, "segment_index": index + 1,
                                 "start_frame": a, "end_frame": b, "gt": label,
                                 "pred": next(iter(pred_ids)), "detections": len(frames)})
        if cursor != end + 1:
            raise ValueError(f"Track {tid} intervals do not cover through end frame {end}")

    pairs = [(a["gt"] == b["gt"], a["pred"] == b["pred"]) for a, b in combinations(segments, 2)]
    gt_to_segments: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pred_to_gt: dict[int, set[str]] = defaultdict(set)
    for seg in segments:
        gt_to_segments[seg["gt"]].append(seg)
        pred_to_gt[seg["pred"]].add(seg["gt"])
    switches = overlaps = extra_fragments = fragmented_people = 0
    per_person = {}
    for gt, parts in gt_to_segments.items():
        parts.sort(key=lambda x: (x["start_frame"], x["end_frame"], x["local_track_id"]))
        ids = sorted({p["pred"] for p in parts})
        extra = max(0, len(ids) - 1)
        extra_fragments += extra
        fragmented_people += extra > 0
        sw = 0
        for prev, cur in zip(parts, parts[1:]):
            if cur["start_frame"] <= prev["end_frame"]:
                overlaps += 1
            elif cur["pred"] != prev["pred"]:
                sw += 1
        switches += sw
        per_person[gt] = {"predicted_person_ids": ids, "interval_count": len(parts),
                          "predicted_identity_fragments": len(ids), "sequential_id_switches": sw}
    labeled_detections = sum(s["detections"] for s in segments)
    total_detections = sum(map(len, detections.values()))
    return {
        "track_count": len(by_track), "labeled_intervals": len(segments),
        "uncertain_or_pending_intervals": sum(1 for t in by_track.values() for s in t.get("segments", [])
                                                if s.get("review_status") != "labeled"),
        "reviewed_detection_coverage": labeled_detections / total_detections if total_detections else 0,
        "labeled_detections": labeled_detections, "total_detections": total_detections,
        "ground_truth_person_count": len(gt_to_segments),
        "predicted_person_id_count": len({s["pred"] for s in segments}),
        "pairwise_interval_identity_metrics": pair_metrics(pairs),
        "sequential_id_switches": switches,
        "ground_truth_identities_with_fragmentation": fragmented_people,
        "extra_predicted_identity_fragments": extra_fragments,
        "overlapping_same_identity_interval_transitions": overlaps,
        "false_merge_predicted_ids": {str(pid): sorted(ids) for pid, ids in pred_to_gt.items() if len(ids) > 1},
        "per_ground_truth_identity": per_person,
        "scope_note": "Pairwise metrics compare labeled track intervals, not per-frame boxes. This is not official MOTChallenge IDF1/HOTA without frame-level ground-truth bounding boxes.",
    }


def main() -> int:
    args = parse_args()
    ann_path, det_path = args.annotations.expanduser().resolve(), args.detections.expanduser().resolve()
    data = json.loads(ann_path.read_text(encoding="utf-8-sig"))
    with det_path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    report = {"annotation_file": str(ann_path), "detections_file": str(det_path), **evaluate(data, rows)}
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        out = args.output.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        print(f"Metrics report written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

