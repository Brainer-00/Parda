"""Run face and structured text redaction together on a local image."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

from .faces import FaceDetector
from .pipeline import process_image
from .policy import SUPPORTED, load_policy
from .text import TextDetector


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/face_detection_yunet_2026may.onnx"))
    parser.add_argument("--profile", choices=["public", "custom"], default="public")
    parser.add_argument("--retain", choices=sorted(SUPPORTED), action="append", default=[])
    parser.add_argument("--confirm-retain", action="store_true",
                        help="Confirm authorization to leave the selected categories visible")
    args = parser.parse_args()
    try:
        if args.input.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError("Use JPG or PNG")
        if args.output.suffix.lower() != ".png" or args.output.exists():
            raise ValueError("Use a new PNG output")
        policy = load_policy(args.profile, args.retain, args.confirm_retain)
        image = cv2.imdecode(np.fromfile(args.input, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Invalid input image")
        result = process_image(image, FaceDetector(args.model), TextDetector(), policy)
        print("Policy:", policy.profile)
        print("Retained categories:", ", ".join(sorted(policy.retain)) or "none")
        for category in sorted(result.detected):
            print(f"{category}: detected={result.detected[category]}, selected for masking={result.masked.get(category, 0)}")
        print(f"Face latency: {result.face_ms:.1f} ms")
        print(f"OCR latency: {result.ocr_ms:.1f} ms")
        print(f"Value-only regions: {result.labels_preserved}")
        print(f"Full-line label fallbacks (uncertain boundary): {result.label_fallbacks}")
        if not result.masked:
            print("No selected detections; export withheld in this feasibility CLI.")
            return 2
        ok, encoded = cv2.imencode(".png", result.image)
        if not ok:
            raise ValueError("Encoding failed")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            stream.write(encoded.tobytes())
        print("Image saved. Review locally; missed and unsupported information may remain visible.")
        return 0
    except Exception as error:
        print(f"Processing stopped ({type(error).__name__}); no raw-frame fallback.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
