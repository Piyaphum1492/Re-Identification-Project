"""Compare first-crop and multi-frame appearance scores on reviewed candidates."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-samples-per-track", type=int, default=8)
    parser.add_argument("--model", default="osnet_x1_0_msmt17_combineall")
    return parser.parse_args()


def select_rows(rows: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
    usable = [r for r in rows if float(r["confidence"]) >= 0.50
              and int(r["x2"]) - int(r["x1"]) >= 40
              and int(r["y2"]) - int(r["y1"]) >= 80]
    if len(usable) <= limit:
        return usable
    indices = np.linspace(0, len(usable) - 1, limit, dtype=int)
    return [usable[i] for i in sorted(set(indices.tolist()))]


def load_embeddings(video: Path, rows_by_track: dict[int, list[dict[str, str]]], model_name: str,
                    device: str, limit: int) -> dict[int, list[np.ndarray]]:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    os.environ.setdefault("HF_HOME", str(project_root / "data" / "huggingface"))
    os.environ.setdefault("REID_CACHE_DIR", str(project_root / "data" / "reid"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from reid import ReIDModel

    model = ReIDModel.from_pretrained(model_name, device=device)
    selected = {tid: select_rows(rows, limit) for tid, rows in rows_by_track.items()}
    by_frame: dict[int, list[tuple[int, dict[str, str]]]] = defaultdict(list)
    for tid, rows in selected.items():
        for row in rows:
            by_frame[int(row["frame"])].append((tid, row))
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video {video}")
    crop_paths: list[tuple[int, Path]] = []
    with tempfile.TemporaryDirectory(prefix="reid_tracklet_crops_") as temp_dir:
        temp_path = Path(temp_dir)
        try:
            target_frames = set(by_frame)
            frame_index = 0
            while target_frames:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_index not in target_frames:
                    frame_index += 1
                    continue
                entries = by_frame[frame_index]
                height, width = frame.shape[:2]
                crops, valid_entries = [], []
                for tid, row in entries:
                    x1, y1, x2, y2 = (int(row[k]) for k in ("x1", "y1", "x2", "y2"))
                    x1, x2 = max(0, x1), min(width, x2)
                    y1, y2 = max(0, y1), min(height, y2)
                    if x2 - x1 >= 40 and y2 - y1 >= 80:
                        crops.append(frame[y1:y2, x1:x2])
                        valid_entries.append(tid)
                for crop, tid in zip(crops, valid_entries):
                    path = temp_path / f"{tid}_{frame_index}_{len(crop_paths)}.jpg"
                    Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).save(path, quality=95)
                    crop_paths.append((tid, path))
                target_frames.remove(frame_index)
                frame_index += 1
        finally:
            capture.release()
        paths = [str(path) for _, path in crop_paths]
        vectors = np.asarray(model.extract_embeddings_from_paths(paths, batch_size=64, num_workers=0), dtype=np.float32)
        result: dict[int, list[np.ndarray]] = defaultdict(list)
        for (tid, _), vector in zip(crop_paths, vectors):
            norm = float(np.linalg.norm(vector))
            if norm > 0 and np.isfinite(vector).all():
                result[tid].append(vector / norm)
    return result


def scores_for_pair(query: list[np.ndarray], gallery: list[np.ndarray]) -> dict[str, float] | None:
    if not query or not gallery:
        return None
    matrix = np.clip(np.asarray(query) @ np.asarray(gallery).T, -1.0, 1.0)
    flat = np.sort(matrix.reshape(-1))[::-1]
    query_top3 = np.sort(matrix, axis=1)[:, -min(3, matrix.shape[1]):].mean(axis=1)
    q_centroid = np.mean(query, axis=0)
    g_centroid = np.mean(gallery, axis=0)
    centroid_den = float(np.linalg.norm(q_centroid) * np.linalg.norm(g_centroid))
    return {
        "first_top3": float(np.sort(matrix[0])[-min(3, matrix.shape[1]):].mean()),
        "multi_mean": float(matrix.mean()),
        "multi_top3": float(query_top3.mean()),
        "multi_best3": float(flat[: min(3, len(flat))].mean()),
        "multi_centroid": float(np.dot(q_centroid, g_centroid) / centroid_den) if centroid_den else 0.0,
        "multi_max": float(matrix.max()),
    }


def metric(labels: list[tuple[float, bool]], threshold: float) -> dict[str, Any]:
    tp = fp = tn = fn = 0
    for score, actual_same in labels:
        predicted_same = score >= threshold
        if actual_same and predicted_same: tp += 1
        elif predicted_same: fp += 1
        elif actual_same: fn += 1
        else: tn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
    return {"threshold": threshold, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


def main() -> int:
    args = parse_args()
    video, detections, summary_path, annotations_path = [p.expanduser().resolve() for p in
                                                          (args.video, args.detections, args.summary, args.annotations)]
    with detections.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["local_track_id"])].append(row)
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    annotations = json.loads(annotations_path.read_text(encoding="utf-8-sig"))
    embeddings = load_embeddings(video, grouped, args.model, args.device, args.max_samples_per_track)
    person_to_tracks: dict[int, list[int]] = defaultdict(list)
    for tid_text, pid in summary.get("local_track_to_person_id", {}).items():
        person_to_tracks[int(pid)].append(int(tid_text))

    pair_rows = []
    for item in annotations.get("annotations", []):
        if item.get("label") not in {"same", "different"}:
            continue
        query_id = int(item["local_track_id"])
        gallery_ids = [int(x) for x in item.get("gallery_local_track_ids", [])]
        if not gallery_ids:
            gallery_ids = person_to_tracks.get(int(item["candidate_person_id"]), [])
        query = embeddings.get(query_id, [])
        gallery = [vec for tid in gallery_ids for vec in embeddings.get(tid, [])]
        scores = scores_for_pair(query, gallery)
        if scores is None:
            continue
        pair_rows.append({"candidate_key": item.get("candidate_key"), "label": item["label"],
                          "similarity_original": float(item["similarity"]),
                          "query_samples": len(query), "gallery_samples": len(gallery), **scores})

    methods = ["similarity_original", "first_top3", "multi_mean", "multi_top3", "multi_best3", "multi_centroid", "multi_max"]
    thresholds = [round(x, 3) for x in np.arange(0.35, 0.851, 0.025)]
    sweeps = {}
    for method in methods:
        pairs = [(float(r[method]), r["label"] == "same") for r in pair_rows]
        valid = [x for x in pairs if x[1] is not None]
        sweeps[method] = [metric(valid, threshold) for threshold in thresholds]
    output = {
        "video": str(video), "annotation_file": str(annotations_path),
        "sampled_tracks": len(embeddings), "max_samples_per_track": args.max_samples_per_track,
        "labeled_candidate_pairs_scored": len(pair_rows), "pairs_without_valid_embeddings":
        sum(1 for x in annotations.get("annotations", []) if x.get("label") in {"same", "different"}) - len(pair_rows),
        "candidate_pairs": pair_rows, "threshold_sweeps": sweeps,
        "scope_note": "Diagnostic comparison on the reviewed candidate set. It uses full tracklets and is non-causal; validate a streaming implementation separately before deployment.",
    }
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Scored {len(pair_rows)} labeled candidate pairs; report: {output_path}")
    for method in methods:
        best = max(sweeps[method], key=lambda x: x["f1"] if x["f1"] is not None else -1)
        print(method, "best F1", best["f1"], "threshold", best["threshold"], "P", best["precision"], "R", best["recall"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

