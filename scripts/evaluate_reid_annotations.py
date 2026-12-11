"""Score human-reviewed Re-ID candidates against the current similarity threshold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate exported Re-ID candidate annotations.")
    parser.add_argument("--annotations", type=Path, required=True, help="JSON downloaded from the local review page.")
    parser.add_argument("--threshold", type=float, help="Override the threshold stored in the annotation file.")
    parser.add_argument("--output", type=Path, help="Optional path for the metrics JSON report.")
    return parser.parse_args()


def binary_metrics(annotations: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    labeled = [item for item in annotations if item.get("label") in {"same", "different"}]
    tp = fp = tn = fn = 0
    for item in labeled:
        predicted_same = float(item["similarity"]) >= threshold
        actual_same = item["label"] == "same"
        if predicted_same and actual_same:
            tp += 1
        elif predicted_same:
            fp += 1
        elif actual_same:
            fn += 1
        else:
            tn += 1

    total = len(labeled)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall else None
    return {
        "threshold": threshold,
        "labeled_binary_pairs": total,
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / total if total else None,
        "predicted_matches": tp + fp,
    }


def main() -> int:
    args = parse_args()
    annotation_path = args.annotations.expanduser().resolve()
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Annotation file does not exist: {annotation_path}")
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    annotations = data.get("annotations", [])
    if not annotations:
        raise ValueError("The annotation file contains no candidate pairs.")

    threshold = args.threshold if args.threshold is not None else float(data.get("similarity_threshold", 0.78))
    current = binary_metrics(annotations, threshold)
    known = [item for item in annotations if item.get("label") in {"same", "different"}]
    same_count = sum(item["label"] == "same" for item in known)
    different_count = sum(item["label"] == "different" for item in known)
    uncertain_count = sum(item.get("label") == "uncertain" for item in annotations)
    pending_count = sum(item.get("label") not in {"same", "different", "uncertain"} for item in annotations)

    curve = [
        binary_metrics(annotations, round(step / 100, 2))
        for step in range(50, 96, 5)
    ]
    report = {
        "annotation_file": str(annotation_path),
        "labeled_same": same_count,
        "labeled_different": different_count,
        "uncertain": uncertain_count,
        "pending": pending_count,
        "current_threshold_metrics": current,
        "threshold_sweep": curve,
        "scope_note": (
            "This evaluates similarity-threshold decisions on reviewed candidate pairs only. "
            "It does not measure missed candidates, multi-candidate ambiguity margins, or full-video IDF1/HOTA. "
            "Use a separate held-out set before changing production thresholds."
        ),
        "small_sample_note": (
            "Fewer than 20 labeled binary pairs: treat all metrics as exploratory."
            if len(known) < 20
            else "Review class balance and use a held-out split before calibration."
        ),
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        output_path = args.output.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
        print(f"Metrics report written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
