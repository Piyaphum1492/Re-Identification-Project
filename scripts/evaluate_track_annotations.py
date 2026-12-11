"""Evaluate global Re-ID IDs against reviewed ground-truth local tracks."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure identity fragmentation and false merges for a whole video run.")
    parser.add_argument("--annotations", type=Path, required=True, help="Exported track-level annotation JSON.")
    parser.add_argument("--detections", type=Path, required=True, help="Phase 3 detection CSV from the same run.")
    parser.add_argument("--output", type=Path, help="Optional metrics JSON output path.")
    return parser.parse_args()


def pairwise_metrics(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for actual_same, predicted_same in pairs:
        if actual_same and predicted_same:
            tp += 1
        elif predicted_same:
            fp += 1
        elif actual_same:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall else None
    total = len(pairs)
    return {
        "pairs": total,
        "true_positive_same_person": tp,
        "false_positive_merge_different_people": fp,
        "true_negative_different_people": tn,
        "false_negative_split_same_person": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / total if total else None,
    }


def evaluate(annotation_data: dict[str, Any], detection_rows: list[dict[str, str]]) -> dict[str, Any]:
    annotations = annotation_data.get("annotations", [])
    by_track: dict[int, dict[str, Any]] = {}
    for item in annotations:
        local_id = int(item["local_track_id"])
        by_track[local_id] = item

    predicted_ids: dict[int, set[int]] = defaultdict(set)
    for row in detection_rows:
        predicted_ids[int(row["local_track_id"])].add(int(row["person_id"]))
    for local_id, ids in predicted_ids.items():
        if len(ids) > 1:
            raise ValueError(f"Local track {local_id} maps to multiple predicted person IDs: {sorted(ids)}")

    reviewed = [item for item in by_track.values() if item.get("review_status") == "labeled" and item.get("ground_truth_person_id")]
    uncertain = [item for item in by_track.values() if item.get("review_status") == "uncertain"]
    pending = [item for item in by_track.values() if item.get("review_status") == "pending"]
    missing_prediction = [item for item in reviewed if int(item["local_track_id"]) not in predicted_ids]
    if missing_prediction:
        ids = [int(item["local_track_id"]) for item in missing_prediction]
        raise ValueError(f"Reviewed tracks are missing from the detection CSV: {ids}")

    pairs: list[tuple[bool, bool]] = []
    for left, right in combinations(reviewed, 2):
        left_local, right_local = int(left["local_track_id"]), int(right["local_track_id"])
        same_gt = str(left["ground_truth_person_id"]).strip() == str(right["ground_truth_person_id"]).strip()
        same_pred = next(iter(predicted_ids[left_local])) == next(iter(predicted_ids[right_local]))
        pairs.append((same_gt, same_pred))

    gt_to_tracks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pred_to_gt: dict[int, set[str]] = defaultdict(set)
    for item in reviewed:
        local_id = int(item["local_track_id"])
        gt_id = str(item["ground_truth_person_id"]).strip()
        pred_id = next(iter(predicted_ids[local_id]))
        gt_to_tracks[gt_id].append(item)
        pred_to_gt[pred_id].add(gt_id)

    id_switches = 0
    fragmented_identity_count = 0
    extra_identity_fragment_count = 0
    overlapping_same_identity_tracks = 0
    per_identity: dict[str, dict[str, Any]] = {}
    for gt_id, tracks in gt_to_tracks.items():
        tracks.sort(key=lambda item: (int(item["start_frame"]), int(item["local_track_id"])))
        ids = [next(iter(predicted_ids[int(item["local_track_id"])])) for item in tracks]
        extra_fragments = max(0, len(set(ids)) - 1)
        fragmented_identity_count += extra_fragments > 0
        extra_identity_fragment_count += extra_fragments
        switches_for_identity = 0
        for previous, current in zip(tracks, tracks[1:]):
            if int(current["start_frame"]) <= int(previous["end_frame"]):
                overlapping_same_identity_tracks += 1
                continue
            previous_pred = next(iter(predicted_ids[int(previous["local_track_id"])]))
            current_pred = next(iter(predicted_ids[int(current["local_track_id"])]))
            if previous_pred != current_pred:
                switches_for_identity += 1
        id_switches += switches_for_identity
        per_identity[gt_id] = {
            "local_track_ids": [int(item["local_track_id"]) for item in tracks],
            "predicted_person_ids": ids,
            "predicted_identity_fragments": len(set(ids)),
            "sequential_id_switches": switches_for_identity,
        }

    false_merge_person_ids = {
        str(pred_id): sorted(gt_ids)
        for pred_id, gt_ids in pred_to_gt.items()
        if len(gt_ids) > 1
    }
    labeled_track_count = len(reviewed)
    distinct_gt_count = len(gt_to_tracks)
    distinct_predicted_count = len({next(iter(predicted_ids[int(item["local_track_id"])])) for item in reviewed})
    return {
        "track_count_in_annotation_file": len(by_track),
        "reviewed_labeled_tracks": labeled_track_count,
        "uncertain_tracks": len(uncertain),
        "pending_tracks": len(pending),
        "review_coverage": labeled_track_count / len(by_track) if by_track else 0.0,
        "ground_truth_person_count": distinct_gt_count,
        "predicted_person_id_count_on_reviewed_tracks": distinct_predicted_count,
        "pairwise_identity_metrics": pairwise_metrics(pairs),
        "sequential_id_switches": id_switches,
        "ground_truth_identities_with_fragmentation": fragmented_identity_count,
        "extra_predicted_identity_fragments": extra_identity_fragment_count,
        "overlapping_same_identity_track_transitions": overlapping_same_identity_tracks,
        "false_merge_predicted_ids": false_merge_person_ids,
        "per_ground_truth_identity": per_identity,
        "scope_note": (
            "Metrics compare reviewed ByteTrack track segments, not per-frame bounding-box matches. "
            "ID switches count adjacent, non-overlapping segments assigned to the same ground-truth person. "
            "This is not official MOTChallenge IDF1/HOTA because the annotation page labels track identity, "
            "not every frame-level ground-truth box."
        ),
        "holdout_note": "Use identities or time sections not used for threshold/model selection as a held-out validation set.",
    }


def main() -> int:
    args = parse_args()
    annotation_path = args.annotations.expanduser().resolve()
    detections_path = args.detections.expanduser().resolve()
    if not annotation_path.is_file() or not detections_path.is_file():
        raise FileNotFoundError("Both the annotation JSON and matching detections CSV must exist.")
    annotation_data = json.loads(annotation_path.read_text(encoding="utf-8"))
    with detections_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    report = {
        "annotation_file": str(annotation_path),
        "detections_file": str(detections_path),
        **evaluate(annotation_data, rows),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Metrics report written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
