"""Aggregate reviewed candidate-pair threshold sweeps across video runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports",
        nargs="+",
        type=Path,
        default=[
            Path("processed/reid_review/metrics_latest.json"),
            Path("processed/normal_reid_review/metrics.json"),
            Path("processed/suspicious_reid_review/metrics.json"),
            Path("processed/video_reid_review/metrics.json"),
        ],
    )
    parser.add_argument("--output", type=Path, default=Path("processed/multivideo_candidate_metrics.json"))
    return parser.parse_args()


def safe_div(n: int, d: int) -> float | None:
    return n / d if d else None


def aggregate(reports: list[dict[str, Any]]) -> dict[str, Any]:
    thresholds = [item["threshold"] for item in reports[0]["threshold_sweep"]]
    combined = []
    for threshold in thresholds:
        rows = [next(x for x in item["threshold_sweep"] if x["threshold"] == threshold) for item in reports]
        tp, fp, tn, fn = (sum(int(x[key]) for x in rows) for key in
                          ("true_positive", "false_positive", "true_negative", "false_negative"))
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        combined.append({
            "threshold": threshold,
            "reviewed_pairs": tp + fp + tn + fn,
            "true_positive": tp,
            "false_positive": fp,
            "true_negative": tn,
            "false_negative": fn,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall else None,
            "accuracy": safe_div(tp + tn, tp + fp + tn + fn),
        })
    current_thresholds = {r["current_threshold_metrics"]["threshold"] for r in reports}
    same_scores: list[float] = []
    different_scores: list[float] = []
    for report in reports:
        annotation_path = Path(report["annotation_file"])
        source = json.loads(annotation_path.expanduser().read_text(encoding="utf-8-sig"))
        for item in source.get("annotations", []):
            if item.get("label") == "same":
                same_scores.append(float(item["similarity"]))
            elif item.get("label") == "different":
                different_scores.append(float(item["similarity"]))
    auc = None
    if same_scores and different_scores:
        wins = sum((same > diff) + 0.5 * (same == diff)
                   for same in same_scores for diff in different_scores)
        auc = wins / (len(same_scores) * len(different_scores))
    return {
        "schema_version": 1,
        "reports": [{
            "annotation_file": r.get("annotation_file"),
            "labeled_same": r["labeled_same"],
            "labeled_different": r["labeled_different"],
            "uncertain": r["uncertain"],
            "current_threshold_metrics": r["current_threshold_metrics"],
        } for r in reports],
        "total_labeled_same": sum(r["labeled_same"] for r in reports),
        "total_labeled_different": sum(r["labeled_different"] for r in reports),
        "total_uncertain": sum(r["uncertain"] for r in reports),
        "same_score_mean": sum(same_scores) / len(same_scores) if same_scores else None,
        "different_score_mean": sum(different_scores) / len(different_scores) if different_scores else None,
        "candidate_score_auc": auc,
        "current_thresholds": sorted(current_thresholds),
        "combined_threshold_sweep": combined,
        "scope_note": (
            "Exploratory metrics on reviewed candidate pairs only. This does not include identities the system did not propose, "
            "the full inference-time gallery feedback effect, or official IDF1/HOTA. Use separate held-out videos and a full rerun "
            "before adopting a threshold."
        ),
        "decision_note": "Large score overlap between same/different labels indicates the threshold alone may not separate identities reliably.",
    }


def main() -> int:
    args = parse_args()
    data = [json.loads(path.expanduser().resolve().read_text(encoding="utf-8-sig")) for path in args.reports]
    result = aggregate(data)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Aggregated {len(data)} reviewed runs into {output}")
    for row in result["combined_threshold_sweep"]:
        print(f"threshold={row['threshold']:.2f} precision={row['precision']} recall={row['recall']} f1={row['f1']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

