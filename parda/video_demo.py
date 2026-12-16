"""Redact faces and plates in a short local constant-frame-rate MP4."""
import argparse
from pathlib import Path
import sys

from .faces import FaceDetector
from .plates import MODEL, PlateDetector, DetailedPlateDetector
from .surveillance import process_surveillance
from .rtdetr import RTDETRPlateDetector, MODEL as RTDETR_MODEL
from .video import export_video
from .temporal import TemporalMasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plate-model", type=Path, default=MODEL)
    parser.add_argument("--face-model", type=Path, default=Path("models/face_detection_yunet_2026may.onnx"))
    parser.add_argument("--review-copy", action="store_true",
                        help="Local unverified draft: preserve successfully scanned empty frames; may expose missed objects")
    parser.add_argument("--detail-plates", action="store_true",
                        help="Extra overlapping plate scans on large frames; slower")
    parser.add_argument("--rtdetr", action="store_true", help="Experimental alternative plate detector")
    parser.add_argument("--rtdetr-model", type=Path, default=RTDETR_MODEL)
    parser.add_argument("--rtdetr-threshold", type=float, default=.08)
    parser.add_argument("--stabilize", action="store_true",
                        help="Experimental short-gap motion-based mask propagation")
    args = parser.parse_args()
    try:
        faces = FaceDetector(args.face_model)
        plates = (RTDETRPlateDetector(args.rtdetr_model, args.rtdetr_threshold)
                  if args.rtdetr else PlateDetector(args.plate_model))
        if args.rtdetr:
            print(f"Experimental RT-DETR plate threshold: {args.rtdetr_threshold}", flush=True)
        if args.detail_plates:
            plates = DetailedPlateDetector(plates)
            print("Detailed plate scanning: full frame plus overlapping crops", flush=True)
        print("Mode: surveillance / public; rule-based monitoring only", flush=True)
        print("Processing every frame; no audio copied.", flush=True)
        if args.review_copy:
            print("LOCAL REVIEW ONLY: empty detections remain visible; missed faces/plates may be exposed.", flush=True)
        temporal = TemporalMasks() if args.stabilize else None
        if temporal is not None:
            print("Temporal stabilization: up to 8 consecutive missed frames", flush=True)
        summary = export_video(args.input, args.output,
                               lambda frame: process_surveillance(frame, faces, plates, temporal=temporal),
                               review_copy=args.review_copy)
        print(f"Frames: {summary.frames}; black placeholders: {summary.withheld_frames}")
        print(f"Zero-detection frames preserved for local review: {summary.empty_review_frames}")
        print(f"Face detections: {summary.face_detections}; plate candidates: {summary.plate_candidates}")
        if temporal is not None:
            print(f"Tracking-assisted frames: {temporal.propagated_frames}; additional regions: {temporal.propagated_regions}")
        print(f"Output: {summary.width}x{summary.height}, {summary.fps:.3f} FPS")
        print(f"Nominal duration: {summary.frames/summary.fps:.2f} seconds")
        print(f"Wall time: {summary.elapsed_seconds:.2f} seconds; "
              f"processing throughput: {summary.frames/max(summary.elapsed_seconds, 1e-9):.2f} FPS")
        if args.review_copy:
            print("Governance: local_review_only; do not share without checking and correcting missed redactions.")
        else:
            print("Governance: proceed_with_review; review the entire exported clip for misses.")
        return 0
    except KeyboardInterrupt:
        print("Cancelled; no raw-frame fallback.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Processing stopped ({type(error).__name__}); no raw-frame fallback.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
