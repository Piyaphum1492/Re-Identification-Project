"""Detect people and assign within-video track IDs with YOLO and ByteTrack."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("reid.process_video")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect people in a video and render temporary ByteTrack IDs."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to the input video.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Annotated video path (default: processed/<input>_tracked.mp4).",
    )
    parser.add_argument("--model", default="yolo26n.pt", help="Ultralytics model name or weights path.")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker config.")
    parser.add_argument("--confidence", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--device", default="auto", help="Inference device: auto, cpu, or a CUDA device such as 0.")
    parser.add_argument("--image-size", type=int, default=640, help="Inference image size in pixels.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit; 0 processes the full video.")
    parser.add_argument("--log-every", type=int, default=100, help="Print progress every N frames.")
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


def process_video(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    project_root = Path(__file__).resolve().parents[1]
    # Keep model configuration writable and local to this project checkout.
    os.environ.setdefault("YOLO_CONFIG_DIR", str(project_root / "data" / "ultralytics"))
    try:
        import cv2
        from ultralytics import YOLO, settings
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

    output_path = args.output or Path("processed") / f"{input_path.stem}_tracked.mp4"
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
    tracks: dict[int, dict[str, Any]] = defaultdict(
        lambda: {"detections": 0, "first_frame": None, "last_frame": None, "max_confidence": 0.0}
    )
    frame_index = 0
    detection_rows = 0
    started = time.perf_counter()

    try:
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.DictWriter(
                csv_file,
                fieldnames=["frame", "timestamp_seconds", "track_id", "x1", "y1", "x2", "y2", "confidence"],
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
                        color = color_for_track(track_id)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        label = f"Person {track_id}  {confidence:.2f}"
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
                                "track_id": track_id,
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
        "unique_track_ids": len(tracks),
        "detection_rows": detection_rows,
        "processing_seconds": round(elapsed, 3),
        "processing_fps": round(frame_index / elapsed, 3) if elapsed else None,
        "tracks": {str(track_id): values for track_id, values in sorted(tracks.items())},
        "id_scope_note": "ByteTrack IDs are temporary within-video tracks, not persistent person identities.",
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
        LOGGER.error("Video processing failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
