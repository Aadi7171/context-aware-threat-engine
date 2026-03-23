"""
main.py
-------
Entry point for the Context-Aware Threat Engine.

Usage:
    python main.py                          # webcam (device 0)
    python main.py --source video.mp4       # video file
    python main.py --source 0 --conf 0.5   # webcam with higher confidence threshold
    python main.py --source video.mp4 --save output.mp4   # save annotated video
"""

import argparse
import sys
import cv2
from engine import Engine


def parse_args():
    parser = argparse.ArgumentParser(
        description="Context-Aware Threat Engine — Temporal Surveillance System"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Video source: '0' for webcam, or path to a video file (default: 0)",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLOv8 model weights (default: yolov8n.pt, auto-downloaded)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Detection confidence threshold 0-1 (default: 0.4)",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="Path to save annotated output video (e.g. output.mp4). Optional.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Resolve source — numeric string → int (webcam index), else path string
    source = int(args.source) if args.source.isdigit() else args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {args.source}")
        sys.exit(1)

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Optional video writer
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, src_fps, (width, height))
        print(f"[INFO] Saving output to: {args.save}")

    engine = Engine(model_path=args.model, conf_threshold=args.conf)

    print("[INFO] Starting Context-Aware Threat Engine...")
    print("[INFO] Press 'q' to quit | 'p' to pause")
    print()

    paused = False

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("p"):
            paused = not paused
            print("[INFO] Paused" if paused else "[INFO] Resumed")

        if paused:
            continue

        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of stream.")
            break

        # ── Core pipeline ────────────────────────────────────────────────────
        annotated_frame, results = engine.process_frame(frame)

        # Console log for highest threat (only when >= MEDIUM)
        scores = results["scores"]
        if scores:
            top = max(scores.values(), key=lambda x: x["score"])
            if top["level"] in ("MEDIUM", "HIGH", "CRITICAL"):
                print(
                    f"  ⚠  Threat [{top['level']}] Score={top['score']:.0f}  "
                    f"Dwell={top['dwell']:.0f}%  Prox={top['proximity']:.0f}%  "
                    f"FPS={results['fps']:.1f}"
                )

        cv2.imshow("Context-Aware Threat Engine", annotated_frame)

        if writer:
            writer.write(annotated_frame)

    # Cleanup
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("[INFO] Engine stopped.")


if __name__ == "__main__":
    main()
