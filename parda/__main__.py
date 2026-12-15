"""Run the image-only face-redaction feasibility check."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from .faces import FaceDetector
from .redaction import opaque_mask


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Local authorized JPG or PNG")
    parser.add_argument("output", type=Path, help="New PNG output (never overwritten)")
    parser.add_argument("--model", type=Path, default=Path("models/face_detection_yunet_2026may.onnx"))
    args = parser.parse_args()
    try:
        if args.output.suffix.lower() != ".png" or args.output.exists():
            raise ValueError("Use a new PNG output path")
        if args.input.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError("Use a JPG or PNG input")
        image = cv2.imdecode(np.fromfile(args.input, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Input image could not be decoded")
        detector = FaceDetector(args.model)
        start = perf_counter()
        regions = detector.detect(image)
        detection_ms = (perf_counter() - start) * 1000
        if not regions:
            print("No faces detected. Export withheld; missed detections are possible.")
            return 2
        output = opaque_mask(image, regions)
        ok, encoded = cv2.imencode(".png", output)
        if not ok:
            raise ValueError("PNG encoding failed")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            stream.write(encoded.tobytes())
        print(f"Faces detected: {len(regions)}")
        print(f"Detection latency: {detection_ms:.1f} ms")
        print("Face-masked image saved. Inspect locally for missed faces; text is not protected.")
        return 0
    except (OSError, ValueError, cv2.error) as error:
        print(f"Processing stopped ({type(error).__name__}); no raw-frame fallback.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
