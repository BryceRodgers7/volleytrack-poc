"""
VolleyTrack - main tracking entry point.

Runs ByteTrack via YOLOv8 on a video file and prints ball tracking stats
(speed, hit count, trajectory) to the console.

Usage
-----
    python track.py --video path/to/match.mp4

    # Use a specific model:
    python track.py --video match.mp4 --model volleytrack/volleytrack/weights/best.pt

    # Lower confidence threshold and print per-frame trajectory:
    python track.py --video match.mp4 --conf 0.25 --verbose
"""

import argparse
import os
import sys

import cv2
from ultralytics import YOLO

from utils import HitDetector, SpeedTracker, TrajectoryLog

DEFAULT_MODEL = os.path.join("volleytrack", "volleytrack", "weights", "best.pt")
FALLBACK_MODEL = "yolov8n.pt"
DEFAULT_CONF = 0.35
DEFAULT_HIT_THRESHOLD = 0.5
DEFAULT_MIN_SPEED = 20.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track a volleyball in a video file using YOLOv8 + ByteTrack"
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to the input video file",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            f"Path to YOLO weights file. "
            f"Defaults to '{DEFAULT_MODEL}' if it exists, otherwise falls back to "
            f"'{FALLBACK_MODEL}' (pre-trained COCO, no fine-tuning)."
        ),
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF,
        help=f"Detection confidence threshold (default: {DEFAULT_CONF})",
    )
    parser.add_argument(
        "--hit-threshold",
        type=float,
        default=DEFAULT_HIT_THRESHOLD,
        dest="hit_threshold",
        help=(
            f"Negative dot-product threshold for hit detection (default: {DEFAULT_HIT_THRESHOLD}). "
            "Increase to reduce false positives."
        ),
    )
    parser.add_argument(
        "--min-speed",
        type=float,
        default=DEFAULT_MIN_SPEED,
        dest="min_speed",
        help=(
            f"Minimum speed (px/s) required before hit detection activates "
            f"(default: {DEFAULT_MIN_SPEED})"
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-frame trajectory data after processing",
    )
    return parser.parse_args()


def resolve_model(requested: str | None) -> str:
    if requested:
        if not os.path.exists(requested):
            print(f"Error: model file not found: {requested}")
            sys.exit(1)
        return requested

    if os.path.exists(DEFAULT_MODEL):
        return DEFAULT_MODEL

    print(
        f"Warning: fine-tuned weights not found at '{DEFAULT_MODEL}'.\n"
        f"Falling back to '{FALLBACK_MODEL}' (general COCO model).\n"
        "Run 'python train.py' first for best results."
    )
    return FALLBACK_MODEL


def get_video_info(cap: cv2.VideoCapture) -> tuple[int, int, float, int]:
    """Returns (width, height, fps, total_frames)."""
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return width, height, fps, total


def main() -> None:
    args = parse_args()

    if not os.path.exists(args.video):
        print(f"Error: video file not found: {args.video}")
        sys.exit(1)

    model_path = resolve_model(args.model)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error: could not open video: {args.video}")
        sys.exit(1)

    width, height, fps, total_frames = get_video_info(cap)
    cap.release()

    print(
        f"\nProcessing: {args.video} "
        f"({width}x{height} @ {fps:.1f} fps, {total_frames} frames)"
    )
    print(f"Model      : {model_path}")
    print(f"Conf       : {args.conf}  |  Hit threshold: {args.hit_threshold}\n")

    model = YOLO(model_path)

    speed_tracker = SpeedTracker(fps=fps)
    hit_detector = HitDetector(
        dot_product_threshold=args.hit_threshold,
        min_speed_px_s=args.min_speed,
    )
    trajectory = TrajectoryLog()

    prev_cx: float | None = None
    prev_cy: float | None = None

    results_stream = model.track(
        source=args.video,
        tracker="bytetrack.yaml",
        conf=args.conf,
        stream=True,
        verbose=False,
    )

    for frame_idx, result in enumerate(results_stream):
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            speed_tracker.reset()
            hit_detector.reset()
            prev_cx = None
            prev_cy = None
            continue

        # Pick the highest-confidence detection in this frame
        confidences = boxes.conf.cpu().numpy()
        best_idx = int(confidences.argmax())
        xyxy = boxes.xyxy[best_idx].cpu().numpy()

        cx = float((xyxy[0] + xyxy[2]) / 2)
        cy = float((xyxy[1] + xyxy[3]) / 2)

        speed = speed_tracker.update(cx, cy)
        trajectory.record(frame_idx, cx, cy, speed)

        # Velocity vector for hit detection (pixels moved since last frame)
        vx = cx - prev_cx if prev_cx is not None else 0.0
        vy = cy - prev_cy if prev_cy is not None else 0.0
        prev_cx = cx
        prev_cy = cy

        is_hit = hit_detector.update(vx, vy, speed)

        if is_hit:
            print(f"[Frame {frame_idx:05d}] HIT detected  (speed: {speed:6.1f} px/s)")
        elif frame_idx % 30 == 0:
            # Print a progress heartbeat every ~1 second of footage
            print(f"[Frame {frame_idx:05d}] Ball at ({cx:.0f}, {cy:.0f})  speed: {speed:6.1f} px/s")

    if args.verbose:
        print("\n--- Per-frame trajectory ---")
        trajectory.print_verbose()

    trajectory.print_summary(
        video_path=args.video,
        total_video_frames=total_frames,
        hit_count=hit_detector.hit_count,
    )


if __name__ == "__main__":
    main()
