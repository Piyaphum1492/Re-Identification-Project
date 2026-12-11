"""Detect, track, and re-identify people within a single video."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("reid.process_video")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect, track, and re-identify people in a video."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to the input video.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Annotated video path (default: processed/<input>_reidentified.mp4).",
    )
    parser.add_argument("--model", default="yolo26n.pt", help="Ultralytics model name or weights path.")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker config.")
    parser.add_argument("--confidence", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--device", default="auto", help="Inference device: auto, cpu, or a CUDA device such as 0.")
    parser.add_argument("--image-size", type=int, default=640, help="Inference image size in pixels.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit; 0 processes the full video.")
    parser.add_argument("--log-every", type=int, default=100, help="Print progress every N frames.")
    parser.add_argument("--reid-model", default="osnet_x1_0_msmt17_combineall", help="Pretrained appearance model.")
    parser.add_argument("--similarity-threshold", type=float, default=0.78, help="Minimum cosine similarity to reuse a person ID.")
    parser.add_argument("--ambiguity-margin", type=float, default=0.04, help="Required score gap over the second-best identity.")
    parser.add_argument("--reid-inactive-seconds", type=float, default=2.0, help="Only match identities absent for at least this long.")
    parser.add_argument("--reid-min-confidence", type=float, default=0.50, help="Minimum detection confidence for appearance samples.")
    parser.add_argument("--reid-tracklet-aggregation", action="store_true",
                        help="Accumulate multiple crops and retry a rejected track match before finalizing IDs.")
    parser.add_argument("--disable-reid", action="store_true", help="Run Phase 2 tracking only.")
    return parser.parse_args()


def select_device(requested: str) -> str:
    if requested.lower() != "auto":
        return requested
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def color_for_track(track_id: int) -> tuple[int, int, int]:
    """Return a stable, readable BGR color for a track ID."""
    return (
        70 + (track_id * 67) % 170,
        70 + (track_id * 113) % 170,
        70 + (track_id * 151) % 170,
    )


def finalize_tracklet_outputs(
    input_path: Path,
    output_path: Path,
    csv_path: Path,
    local_to_person: dict[int, int],
    reidentified_local_ids: set[int],
    fps: float,
    width: int,
    height: int,
) -> None:
    """Rewrite IDs consistently after delayed tracklet matches are resolved."""
    import cv2

    rows_by_frame: dict[int, list[dict[str, str]]] = defaultdict(list)
    temporary_csv = csv_path.with_name(f"{csv_path.stem}_finalizing.csv")
    with csv_path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        with temporary_csv.open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                local_id = int(row["local_track_id"])
                if local_id in local_to_person:
                    row["person_id"] = str(local_to_person[local_id])
                frame_index = int(row["frame"])
                rows_by_frame[frame_index].append(row)
                writer.writerow(row)
    temporary_csv.replace(csv_path)

    temporary_video = output_path.with_name(f"{output_path.stem}_finalizing.mp4")
    if temporary_video.exists():
        temporary_video.unlink()
    capture = cv2.VideoCapture(str(input_path))
    writer = cv2.VideoWriter(temporary_video.as_posix(), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not capture.isOpened() or not writer.isOpened():
        capture.release()
        writer.release()
        raise RuntimeError("Could not reopen video to render final, consistent tracklet IDs")
    try:
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            for row in rows_by_frame.get(frame_index, []):
                local_id = int(row["local_track_id"])
                person_id = int(row["person_id"])
                x1, y1, x2, y2 = (int(row[key]) for key in ("x1", "y1", "x2", "y2"))
                color = color_for_track(person_id)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                marker = "  RE-ID" if local_id in reidentified_local_ids else ""
                label = f"Person {person_id}{marker}  {float(row['confidence']):.2f}"
                cv2.putText(frame, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, color, 2, cv2.LINE_AA)
            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()
    temporary_video.replace(output_path)


def process_video(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    project_root = Path(__file__).resolve().parents[1]
    # Keep model configuration and downloaded model caches local to this checkout.
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(project_root / "data" / "ultralytics"))
    os.environ.setdefault("HF_HOME", str(project_root / "data" / "huggingface"))
    os.environ.setdefault("REID_CACHE_DIR", str(project_root / "data" / "reid"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        import cv2
        from ultralytics import YOLO, settings
        from backend.app.vision.reid.appearance import AppearanceReIdentifier
    except ImportError as exc:
        raise RuntimeError(
            "Video dependencies are missing. Install them with "
            "'.venv\\Scripts\\python.exe -m pip install -r backend\\requirements.txt'."
        ) from exc

    # Keep this video workflow local; do not sync runs to third-party trackers.
    settings.update(
        {"sync": False, "clearml": False, "comet": False, "dvc": False, "mlflow": False, "raytune": False}
    )

    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video does not exist: {input_path}")
    if not 0.0 < args.confidence < 1.0:
        raise ValueError("--confidence must be greater than 0 and less than 1")

    output_path = args.output or Path("processed") / f"{input_path.stem}_reidentified.mp4"
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = output_path.with_name(f"{output_path.stem.replace('_tracked', '')}_detections.csv")
    summary_path = output_path.with_name(f"{output_path.stem.replace('_tracked', '')}_summary.json")

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open the video: {input_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("The input video has invalid frame rate or dimensions.")

    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"OpenCV could not create the output video: {output_path}")

    device = select_device(args.device)
    LOGGER.info("Loading %s on %s", args.model, device)
    model = YOLO(args.model)
    reidentifier = None
    if not args.disable_reid:
        reid_device = "cuda:0" if device == "0" else device
        LOGGER.info("Loading appearance model %s on %s", args.reid_model, reid_device)
        reidentifier = AppearanceReIdentifier(
            device=reid_device,
            model_name=args.reid_model,
            similarity_threshold=args.similarity_threshold,
            ambiguity_margin=args.ambiguity_margin,
            inactive_frames=round(args.reid_inactive_seconds * fps),
            min_detection_confidence=args.reid_min_confidence,
            aggregate_tracklets=args.reid_tracklet_aggregation,
        )
    tracks: dict[int, dict[str, Any]] = defaultdict(
        lambda: {"detections": 0, "first_frame": None, "last_frame": None, "max_confidence": 0.0}
    )
    local_to_person: dict[int, int] = {}
    reidentified_local_ids: set[int] = set()
    frame_index = 0
    detection_rows = 0
    started = time.perf_counter()

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "frame", "timestamp_seconds", "local_track_id", "person_id",
                    "reid_similarity", "candidate_person_id", "identity_event",
                    "x1", "y1", "x2", "y2", "confidence",
                ],
            )
            csv_writer.writeheader()
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                result = model.track(
                    frame,
                    persist=True,
                    classes=[0],
                    conf=args.confidence,
                    tracker=args.tracker,
                    device=device,
                    imgsz=args.image_size,
                    verbose=False,
                )[0]
                boxes = result.boxes
                if boxes is not None and boxes.id is not None:
                    xyxy = boxes.xyxy.cpu().tolist()
                    ids = boxes.id.int().cpu().tolist()
                    confidences = boxes.conf.cpu().tolist()
                    timestamp = frame_index / fps
                    for coords, track_id, confidence in zip(xyxy, ids, confidences):
                        x1, y1, x2, y2 = (int(value) for value in coords)
                        person_id = track_id
                        similarity = None
                        candidate_person_id = None
                        identity_event = "tracking_only"
                        if reidentifier is not None:
                            person_id, similarity, identity_event, candidate_person_id = reidentifier.resolve(
                                local_track_id=track_id,
                                frame=frame,
                                box=(x1, y1, x2, y2),
                                confidence=confidence,
                                frame_index=frame_index,
                            )
                            local_to_person[track_id] = person_id
                            if identity_event == "reidentified":
                                reidentified_local_ids.add(track_id)

                        color = color_for_track(person_id)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        marker = "  RE-ID" if track_id in reidentified_local_ids else ""
                        label = f"Person {person_id}{marker}  {confidence:.2f}"
                        label_top = max(22, y1 - 8)
                        cv2.putText(
                            frame,
                            label,
                            (x1, label_top),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2,
                            cv2.LINE_AA,
                        )
                        csv_writer.writerow(
                            {
                                "frame": frame_index,
                                "timestamp_seconds": f"{timestamp:.3f}",
                                "local_track_id": track_id,
                                "person_id": person_id,
                                "reid_similarity": f"{similarity:.5f}" if similarity is not None else "",
                                "candidate_person_id": candidate_person_id if candidate_person_id is not None else "",
                                "identity_event": identity_event,
                                "x1": x1,
                                "y1": y1,
                                "x2": x2,
                                "y2": y2,
                                "confidence": f"{confidence:.5f}",
                            }
                        )
                        track = tracks[track_id]
                        track["detections"] += 1
                        track["first_frame"] = frame_index if track["first_frame"] is None else track["first_frame"]
                        track["last_frame"] = frame_index
                        track["max_confidence"] = max(track["max_confidence"], confidence)
                        detection_rows += 1

                writer.write(frame)
                frame_index += 1
                if args.log_every > 0 and frame_index % args.log_every == 0:
                    LOGGER.info("Processed %s/%s frames", frame_index, frame_count or "?")
                if args.max_frames > 0 and frame_index >= args.max_frames:
                    break
    finally:
        capture.release()
        writer.release()

    if reidentifier is not None and args.reid_tracklet_aggregation:
        local_to_person = dict(reidentifier.local_to_person)
        finalize_tracklet_outputs(
            input_path, output_path, csv_path, local_to_person, reidentified_local_ids, fps, width, height
        )
        LOGGER.info("Finalized CSV/video with stable tracklet-level person IDs")

    elapsed = time.perf_counter() - started
    summary = {
        "input": str(input_path),
        "output": str(output_path),
        "tracker": args.tracker,
        "model": args.model,
        "device": device,
        "fps": fps,
        "width": width,
        "height": height,
        "frames_processed": frame_index,
        "unique_local_track_ids": len(tracks),
        "persistent_person_ids": reidentifier.identity_count if reidentifier is not None else len(tracks),
        "detection_rows": detection_rows,
        "processing_seconds": round(elapsed, 3),
        "processing_fps": round(frame_index / elapsed, 3) if elapsed else None,
        "tracks": {str(track_id): values for track_id, values in sorted(tracks.items())},
        "local_track_to_person_id": {str(k): v for k, v in sorted(local_to_person.items())},
        "reidentification_model": reidentifier.model_name if reidentifier is not None else None,
        "reidentification_threshold": reidentifier.similarity_threshold if reidentifier is not None else None,
        "reidentification_inactive_frames": reidentifier.inactive_frames if reidentifier is not None else None,
        "reidentification_min_confidence": reidentifier.min_detection_confidence if reidentifier is not None else None,
        "reidentification_min_gallery_samples": reidentifier.min_gallery_samples_for_match if reidentifier is not None else None,
        "reidentification_tracklet_aggregation": bool(reidentifier and reidentifier.aggregate_tracklets),
        "reidentification_events": reidentifier.reidentification_events if reidentifier is not None else [],
        "id_scope_note": (
            "Person IDs are matched within this video session using appearance embeddings; "
            "uncertain matches receive a new ID. Embeddings are not persisted across runs."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Wrote annotated video: %s", output_path)
    LOGGER.info("Wrote detections: %s", csv_path)
    LOGGER.info("Wrote summary: %s", summary_path)
    return output_path, csv_path, summary_path


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    try:
        process_video(args)
    except Exception as exc:
        detail = f" ({exc.__cause__})" if exc.__cause__ else ""
        LOGGER.error("Video processing failed: %s%s", exc, detail)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

