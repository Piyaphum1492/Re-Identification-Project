"""Aggregate multi-frame Re-ID score experiments with leave-one-video-out checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


METHODS = ["similarity_original", "first_top3", "multi_mean", "multi_top3",
           "multi_best3", "multi_centroid", "multi_max"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, default=[
        Path("processed/reid_review/tracklet_aggregation.json"),
        Path("processed/normal_reid_review/tracklet_aggregation.json"),
        Path("processed/suspicious_reid_review/tracklet_aggregation.json"),
        Path("processed/video_reid_review/tracklet_aggregation.json"),
    ])
    parser.add_argument("--output", type=Path, default=Path("processed/multivideo_tracklet_experiment.json"))
    return parser.parse_args()


def score(labels: list[tuple[float, bool]], threshold: float) -> dict[str, Any]:
    tp = sum(s >= threshold and same for s, same in labels)
    fp = sum(s >= threshold and not same for s, same in labels)
    tn = sum(s < threshold and not same for s, same in labels)
    fn = sum(s < threshold and same for s, same in labels)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if recall == 0.0:
        f1 = 0.0
    elif precision is not None and recall is not None and precision + recall:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None
    return {"pairs": len(labels), "threshold": threshold, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


def auc(labels: list[tuple[float, bool]]) -> float | None:
    positives = [s for s, same in labels if same]
    negatives = [s for s, same in labels if not same]
    if not positives or not negatives:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives) / (len(positives) * len(negatives))


def main() -> int:
    args = parse_args()
    reports = [json.loads(p.expanduser().resolve().read_text(encoding="utf-8-sig")) for p in args.reports]
    pairs_by_video = {Path(r["video"]).stem: r["candidate_pairs"] for r in reports}
    thresholds = [round(float(x), 3) for x in np.arange(0.35, 0.851, 0.025)]
    pooled: dict[str, Any] = {}
    leave_one_video_out: dict[str, Any] = {}
    for method in METHODS:
        all_pairs = [(float(x[method]), x["label"] == "same") for r in reports for x in r["candidate_pairs"]]
        pooled[method] = {"auc": auc(all_pairs), "threshold_sweep": [score(all_pairs, t) for t in thresholds]}
        folds = {}
        for heldout, rows in pairs_by_video.items():
            train = [(float(x[method]), x["label"] == "same") for video, other in pairs_by_video.items()
                     if video != heldout for x in other]
            test = [(float(x[method]), x["label"] == "same") for x in rows]
            best = max((score(train, t) for t in thresholds), key=lambda x: x["f1"] if x["f1"] is not None else -1)
            folds[heldout] = {"train_threshold": best["threshold"], "train_metrics": best,
                              "test_metrics": score(test, best["threshold"])}
        leave_one_video_out[method] = folds
    output = {
        "schema_version": 1,
        "videos": [{"video": Path(r["video"]).stem, "pairs_scored": r["labeled_candidate_pairs_scored"],
                    "sampled_tracks": r["sampled_tracks"], "scope_note": r["scope_note"]} for r in reports],
        "methods": pooled,
        "leave_one_video_out": leave_one_video_out,
        "scope_note": "Offline diagnostic only: full tracklet samples include future frames, so this is not a causal/online result. Candidate-only labels are selected by the current system and may omit missed matches. Validate a streaming implementation and untouched videos before deployment.",
    }
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}")
    for method, data in pooled.items():
        best = max(data["threshold_sweep"], key=lambda x: x["f1"] if x["f1"] is not None else -1)
        fold_f1 = [x["test_metrics"]["f1"] for x in leave_one_video_out[method].values()]
        print(f"{method}: pooled AUC={data['auc']:.3f}, best F1={best['f1']}, threshold={best['threshold']}, LOO test F1={fold_f1}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

